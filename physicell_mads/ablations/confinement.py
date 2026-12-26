"""Confinement, Neural Tier-3, and Multi-Start Tier-0/Tier-2 Audits (Exp C1, C2, C3, C4).

Follows Multi-Agent Differentiable Simulators (arXiv:2612.22657) Section 5.2 (Historical Confinement,
Neural Tier-3 closure, Tier-0 + held-out Tier-2 regularities) and Section 5.3 (Counterfactual Policy
Confinement) without mutating any core simulator file.
"""

from __future__ import annotations

import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from physicell_mads.biofvm_2d import (
    accumulate_cell_rates_2d,
    biofvm_diffusion_decay_step_fast_2d,
    biofvm_reaction_step_grid_2d,
    compute_gradients_2d,
    sample_field_bilinear_2d,
)
from physicell_mads.browning_data import DaySummary, score_spheroid_rmse
from physicell_mads.cancer_immune_2d import (
    CancerImmune2DConfig,
    CancerImmune2DObs,
    CancerImmune2DState,
    Ozik6DParams,
    _obs_from_state,
    _smooth_box,
    default_ozik_params,
    hard_evasion_ozik_params,
    pack_ozik_unconstrained,
    simulate_ozik_day14_checkpoint,
    simulate_ozik_immune_phase,
    unpack_ozik_unconstrained,
)
from physicell_mads.cancer_immune_2d import (
    _phi1 as _ci_phi1,
)
from physicell_mads.cancer_immune_2d import (
    _smooth_clip01 as _ci_smooth_clip01,
)
from physicell_mads.constants import CANCER_IMMUNE_2D_DEFAULTS, PHYSICELL_BIOPHYSICS
from physicell_mads.mechanics_2d import (
    adams_bashforth_position_step_2d,
    elastic_docking_velocity_2d,
    pairwise_mechanics_velocity_2d,
    smooth_virtual_wall_velocity_2d,
)
from physicell_mads.spheroid_2d import (
    Spheroid2DConfig,
    Spheroid2DObs,
    Spheroid2DParams,
    Spheroid2DState,
    _compute_observables,
    _phi1,
    _smooth_clip01,
    _smooth_min_pos,
    _v3_bidirectional_tree_mitosis,
    make_initial_spheroid_state,
    simulate_spheroid_2d,
    unpack_unconstrained,
)

jax.config.update("jax_enable_x64", True)

Array = jax.Array

OZIK_PARAM_NAMES = (
    "d1_immune_apoptosis_rate_per_min",
    "d2_oncoprotein_threshold",
    "d3_immune_kill_rate_per_min",
    "d4_immune_attachment_rate_per_min",
    "d5_immune_attachment_lifetime_min",
    "d6_immune_migration_bias",
)


def score_unconstrained_spheroid_rmse(
    pred_r_um: np.ndarray,
    pred_phi: np.ndarray,
    pred_eta: np.ndarray,
    summaries: tuple[DaySummary, ...],
) -> dict[str, Any]:
    """Compute RMSE even if an unconfined model violates ``0 <= eta <= phi < 1``, refusing NaNs."""
    p_r = np.asarray(pred_r_um, dtype=np.float64)
    p_phi = np.asarray(pred_phi, dtype=np.float64)
    p_eta = np.asarray(pred_eta, dtype=np.float64)
    for name, arr in (("pred_r_um", p_r), ("pred_phi", p_phi), ("pred_eta", p_eta)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values")
    if not (len(p_r) == len(p_phi) == len(p_eta) == len(summaries)):
        raise ValueError("Prediction lengths must match number of day summaries")

    obs_r = np.array([s.mean_r_um for s in summaries], dtype=np.float64)
    obs_phi = np.array([s.mean_phi for s in summaries], dtype=np.float64)
    obs_eta = np.array([s.mean_eta for s in summaries], dtype=np.float64)

    rmse_r = float(np.sqrt(np.mean((p_r - obs_r) ** 2)))
    rmse_phi = float(np.sqrt(np.mean((p_phi - obs_phi) ** 2)))
    rmse_eta = float(np.sqrt(np.mean((p_eta - obs_eta) ** 2)))
    composite = float(np.sqrt(((rmse_r / 350.0) ** 2 + rmse_phi**2 + rmse_eta**2) / 3.0))

    viol_mask = (p_r <= 0.0) | (p_eta < -1e-12) | (p_phi >= 1.0 + 1e-12) | (p_eta > p_phi + 1e-12)
    return {
        "rmse_r_um": rmse_r,
        "rmse_phi": rmse_phi,
        "rmse_eta": rmse_eta,
        "composite_nrmse": composite,
        "ordering_violations": int(np.sum(viol_mask)),
        "min_eta": float(np.min(p_eta)),
        "max_phi": float(np.max(p_phi)),
        "max_eta_minus_phi": float(np.max(p_eta - p_phi)),
    }


def _day_step_indices(days: np.ndarray, t_init_day: float, dt_macro_min: float) -> np.ndarray:
    return np.rint((days - t_init_day) * 24.0 * 60.0 / dt_macro_min).astype(np.int32)


def _biject_scalar(u: Array, lo: float, hi: float) -> Array:
    return lo + (hi - lo) * jax.nn.sigmoid(u)


def _inv_biject_scalar(val: float, lo: float, hi: float) -> float:
    p = float(np.clip((val - lo) / (hi - lo), 1e-6, 1.0 - 1e-6))
    return float(np.log(p / (1.0 - p)))


# =============================================================================
# Exp C1: Browning Historical Confinement Ablation (Mirror of French Table 5)
# =============================================================================


def _mitosis_with_tau(
    m_prolif: Array,
    m_arrest: Array,
    m_necr: Array,
    pos: Array,
    *,
    r_parcel: float,
    tau_relay: Array,
    bud_schedule: tuple[tuple[int, int, int], ...],
    bud_dirs: Array,
) -> tuple[Array, Array, Array, Array]:
    """Parameterized version of ``_v3_bidirectional_tree_mitosis`` exposing ``tau_relay``."""
    for p_start, d_start, count in list(reversed(bud_schedule)) + list(bud_schedule):
        p_idx = slice(p_start, p_start + count)
        d_idx = slice(d_start, d_start + count)

        mtp = m_prolif[p_idx] + m_arrest[p_idx] + m_necr[p_idx]
        mtd = m_prolif[d_idx] + m_arrest[d_idx] + m_necr[d_idx]

        exc_p = tau_relay * jax.nn.softplus((mtp - 1.50) / tau_relay)
        cap_d = tau_relay * jax.nn.softplus((1.70 - mtd) / tau_relay)
        dm_pd = _smooth_min_pos(0.50 * exc_p, cap_d)

        exc_d = tau_relay * jax.nn.softplus((mtd - 1.55) / tau_relay)
        cap_p = tau_relay * jax.nn.softplus((1.70 - mtp) / tau_relay)
        dm_dp = _smooth_min_pos(0.50 * exc_d, cap_p)

        fp = dm_pd / (mtp + 1e-12)
        fd = dm_dp / (mtd + 1e-12)
        dp = fp * m_prolif[p_idx] - fd * m_prolif[d_idx]
        da = fp * m_arrest[p_idx] - fd * m_arrest[d_idx]
        dn = fp * m_necr[p_idx] - fd * m_necr[d_idx]

        m_prolif = m_prolif.at[p_idx].add(-dp).at[d_idx].add(dp)
        m_arrest = m_arrest.at[p_idx].add(-da).at[d_idx].add(da)
        m_necr = m_necr.at[p_idx].add(-dn).at[d_idx].add(dn)

        mtd_n = mtd + dp + da + dn
        act_d = jax.nn.sigmoid((mtd_n - 0.15) / 0.03)
        rp = r_parcel * jnp.sqrt(mtp + 0.05)
        teth = pos[p_idx] + (0.95 * rp)[:, None] * bud_dirs[d_idx]
        pos = pos.at[d_idx].set(act_d[:, None] * pos[d_idx] + (1.0 - act_d[:, None]) * teth)

    mt = m_prolif + m_arrest + m_necr
    alive = jax.nn.sigmoid((mt - 0.15) / 0.03)
    exc = tau_relay * jax.nn.softplus((mt - 1.50) / tau_relay)
    cap = tau_relay * jax.nn.softplus((1.70 - mt) / tau_relay) * alive

    diff = pos[:, None, :] - pos[None, :, :]
    d2 = jnp.sum(diff * diff, axis=-1)
    sigma2 = (2.8 * r_parcel) ** 2
    n = mt.shape[0]
    w_loc = jnp.exp(-d2 / (2.0 * sigma2)) * (1.0 - jnp.eye(n, dtype=jnp.float64))
    w_cap = w_loc * cap[None, :]
    sum_wcap = jnp.sum(w_cap, axis=1)

    out_tot = _smooth_min_pos(0.50 * exc, sum_wcap)
    scale_i = out_tot / ((mt + 1e-12) * (sum_wcap + 1e-12))

    sp = scale_i * m_prolif
    sa = scale_i * m_arrest
    sn = scale_i * m_necr
    m_prolif = m_prolif - sp * sum_wcap + sp @ w_cap
    m_arrest = m_arrest - sa * sum_wcap + sa @ w_cap
    m_necr = m_necr - sn * sum_wcap + sn @ w_cap
    return m_prolif, m_arrest, m_necr, pos


def simulate_spheroid_unlocked_temp(
    params: Spheroid2DParams,
    tau_o2_mmhg: Array,
    tau_relay: Array,
    cfg: Spheroid2DConfig,
    r_init_um: float,
    total_days: float,
    *,
    init_phi: float = 0.0,
    init_eta: float = 0.0,
    use_remat: bool = True,
) -> tuple[Spheroid2DState, Spheroid2DObs]:
    """Spheroid rollout with trainable ``tau_o2_mmhg`` and ``tau_relay`` (nests frozen at 0.5/0.025)."""
    bp = PHYSICELL_BIOPHYSICS
    n_steps = round(total_days * 24.0 * 60.0 / cfg.dt_macro_min)
    state0, statics = make_initial_spheroid_state(cfg, r_init_um, init_phi=init_phi, init_eta=init_eta)
    obs0 = _compute_observables(state0, statics)

    r_parcel = float(statics["r_parcel_um"])
    v_parcel = float(statics["v_parcel_um3"])
    bud_dirs = statics["bud_dirs"]
    bud_schedule = statics["bud_schedule"]
    a_x_inv = statics["a_x_inv"]
    a_y_inv = statics["a_y_inv"]
    vols = jnp.full((cfg.n_max,), v_parcel, dtype=jnp.float64)
    sec_zero = jnp.zeros((cfg.n_max,), dtype=jnp.float64)
    sat_o2 = jnp.full((cfg.n_max,), bp.o2_boundary_mmhg, dtype=jnp.float64)
    c_rep = jnp.full((cfg.n_max,), bp.cell_cell_repulsion_strength_um_per_min, dtype=jnp.float64)
    c_adh = jnp.full((cfg.n_max,), bp.cell_cell_adhesion_strength_um_per_min, dtype=jnp.float64)

    def step_fn(state: Spheroid2DState, _step_id: Array) -> tuple[Spheroid2DState, Spheroid2DObs]:
        eff_o2_mass = state.m_prolif + state.m_arrest + bp.o2_dead_relative_uptake * state.m_necr
        upt_o2 = jnp.full((cfg.n_max,), params.o2_uptake_live_per_min, dtype=jnp.float64)
        s_grid, st_grid, u_grid = accumulate_cell_rates_2d(
            (cfg.nx, cfg.ny),
            state.pos,
            vols,
            eff_o2_mass,
            sec_zero,
            sat_o2,
            upt_o2,
            dt=cfg.dt_biofvm_min,
            x_min=cfg.x_min,
            y_min=cfg.y_min,
            dx=cfg.dx_um,
            voxel_volume=cfg.voxel_volume_um3,
            bilinear=True,
            skip_secretion=True,
        )

        def bio_sub(o2_cur: Array, _u: None) -> tuple[Array, Array]:
            o2_u, _, _, o2_led = biofvm_reaction_step_grid_2d(
                o2_cur, s_grid, st_grid, u_grid, voxel_volume=cfg.voxel_volume_um3
            )
            o2_d = biofvm_diffusion_decay_step_fast_2d(
                o2_u, a_x_inv, a_y_inv, dirichlet_value=bp.o2_boundary_mmhg, dirichlet_enabled=True
            )
            return o2_d, o2_led

        o2_next, o2_led_hist = jax.lax.scan(bio_sub, state.o2_grid, None, length=cfg.n_biofvm_substeps)
        po2_cells = sample_field_bilinear_2d(o2_next, state.pos, x_min=cfg.x_min, y_min=cfg.y_min, dx=cfg.dx_um)

        o2_necr_th = bp.o2_necrosis_threshold_mmhg
        o2_necr_max = bp.o2_necrosis_max_mmhg
        o2_prolif_th = o2_necr_th + params.o2_arrest_gap_mmhg
        o2_sat = bp.o2_proliferation_saturation_physioxic_mmhg

        m_p = _smooth_clip01(
            (po2_cells - o2_prolif_th) / jnp.maximum(o2_sat - o2_prolif_th, 1.0),
            tau_o2_mmhg / jnp.maximum(o2_sat - o2_prolif_th, 1.0),
        )
        m_n = _smooth_clip01(
            (o2_necr_th - po2_cells) / (o2_necr_th - o2_necr_max),
            tau_o2_mmhg / (o2_necr_th - o2_necr_max),
        )
        dt = cfg.dt_macro_min
        m_tot_cur = state.m_prolif + state.m_arrest + state.m_necr
        active_prolif = jax.nn.sigmoid((m_tot_cur - 0.25) / 0.03) * (m_tot_cur / (m_tot_cur + 0.05))
        dm_birth = state.m_prolif * jnp.expm1(params.prolif_rate_per_min * m_p * active_prolif * dt)
        m_p_grown = state.m_prolif + dm_birth

        is_arrested = jax.nn.sigmoid((o2_prolif_th - po2_cells) / tau_o2_mmhg)
        r_arr = cfg.r_cycle_relax_per_min * is_arrested
        r_nec = params.necrosis_rate_per_min * m_n
        phi_p = _phi1((r_arr + r_nec) * dt)
        p_to_arr = m_p_grown * (r_arr * dt) * phi_p
        p_to_nec = m_p_grown * (r_nec * dt) * phi_p

        r_re = cfg.r_cycle_relax_per_min * (1.0 - is_arrested)
        phi_a = _phi1((r_re + r_nec) * dt)
        a_to_p = state.m_arrest * (r_re * dt) * phi_a
        a_to_nec = state.m_arrest * (r_nec * dt) * phi_a

        f_clear = -jnp.expm1(-params.necrosis_clearance_per_min * dt)
        nec_cleared = state.m_necr * f_clear

        m_prolif = m_p_grown * jnp.exp(-(r_arr + r_nec) * dt) + a_to_p
        m_arrest = state.m_arrest * jnp.exp(-(r_re + r_nec) * dt) + p_to_arr
        m_necr = state.m_necr * jnp.exp(-params.necrosis_clearance_per_min * dt) + p_to_nec + a_to_nec
        m_cleared = state.m_cleared + nec_cleared
        cum_birth = state.cum_birth + jnp.sum(dm_birth)

        m_prolif, m_arrest, m_necr, pos = _mitosis_with_tau(
            m_prolif,
            m_arrest,
            m_necr,
            state.pos,
            r_parcel=r_parcel,
            tau_relay=tau_relay,
            bud_schedule=bud_schedule,
            bud_dirs=bud_dirs,
        )

        m_tissue = m_prolif + m_arrest + m_necr
        r_floor2 = cfg.min_necrotic_radius_ratio**2
        m_rad_eff = r_floor2 + 0.02 * jax.nn.softplus((m_tissue - r_floor2) / 0.02)
        radii = r_parcel * jnp.sqrt(m_rad_eff)
        alive_mech = jax.nn.sigmoid((m_tissue - 0.15) / 0.03) * (m_tissue / (m_tissue + 0.05))

        def mech_sub(carry: tuple[Array, Array], _u: None) -> tuple[tuple[Array, Array], None]:
            p_cur, _vp = carry
            vel, _ = pairwise_mechanics_velocity_2d(
                p_cur,
                radii,
                alive_mech,
                c_rep,
                c_adh,
                rel_max_adh_dist=bp.relative_maximum_adhesion_distance,
                eps_dist=0.5,
            )
            w_vel = smooth_virtual_wall_velocity_2d(
                p_cur,
                radii,
                x_min=cfg.x_min + cfg.dx_um,
                x_max=cfg.x_max - cfg.dx_um,
                y_min=cfg.y_min + cfg.dx_um,
                y_max=cfg.y_max - cfg.dx_um,
            )
            v_tot = vel + alive_mech[:, None] * w_vel
            v_norm2 = jnp.sum(v_tot * v_tot, axis=-1)
            v_max = 0.50 * r_parcel / max(cfg.dt_mech_min, 0.1)
            r2 = v_norm2 / (v_max * v_max)
            peak_r2 = jnp.sum(r2 * jax.nn.softmax(8.0 * jnp.minimum(r2, 50.0)))
            v_eff = v_tot / jnp.sqrt(1.0 + peak_r2)
            return (p_cur + cfg.dt_mech_min * v_eff, v_eff), None

        (pos_next, prev_vel_next), _ = jax.lax.scan(mech_sub, (pos, state.prev_vel), None, length=cfg.n_mech_substeps)
        ns = Spheroid2DState(
            o2_grid=o2_next,
            pos=pos_next,
            prev_vel=prev_vel_next,
            m_prolif=m_prolif,
            m_arrest=m_arrest,
            m_necr=m_necr,
            m_cleared=m_cleared,
            cum_birth=cum_birth,
        )
        return ns, _compute_observables(ns, statics, o2_ledger_resid=jnp.max(o2_led_hist))

    if use_remat:
        step_fn = jax.checkpoint(step_fn)

    final_st, traj = jax.lax.scan(step_fn, state0, jnp.arange(n_steps, dtype=jnp.int32))
    full_obs = Spheroid2DObs(
        r_area_um=jnp.concatenate([obs0.r_area_um[None], traj.r_area_um]),
        r_spatial_um=jnp.concatenate([obs0.r_spatial_um[None], traj.r_spatial_um]),
        phi=jnp.concatenate([obs0.phi[None], traj.phi]),
        eta=jnp.concatenate([obs0.eta[None], traj.eta]),
        min_o2_mmhg=jnp.concatenate([obs0.min_o2_mmhg[None], traj.min_o2_mmhg]),
        total_live_mass=jnp.concatenate([obs0.total_live_mass[None], traj.total_live_mass]),
        total_necr_mass=jnp.concatenate([obs0.total_necr_mass[None], traj.total_necr_mass]),
        lineage_residual=jnp.concatenate([obs0.lineage_residual[None], traj.lineage_residual]),
        rel_lineage_residual=jnp.concatenate([obs0.rel_lineage_residual[None], traj.rel_lineage_residual]),
        o2_ledger_residual=jnp.concatenate([obs0.o2_ledger_residual[None], traj.o2_ledger_residual]),
        max_cell_mass=jnp.concatenate([obs0.max_cell_mass[None], traj.max_cell_mass]),
    )
    return final_st, full_obs


def init_poststep_corrector_weights(seed: int = 0) -> dict[str, Array]:
    """Zero-initialized 67-weight unconstrained post-step residual corrector outside Tier 0."""
    rng = np.random.default_rng(seed)
    return {
        "w1": jnp.asarray(rng.normal(0.0, 0.35, size=(4, 8)), dtype=jnp.float64),
        "b1": jnp.zeros((8,), dtype=jnp.float64),
        "w2": jnp.zeros((8, 3), dtype=jnp.float64),
        "b2": jnp.zeros((3,), dtype=jnp.float64),
    }


def apply_poststep_corrector(
    weights: dict[str, Array],
    t_rel_days: Array,
    r_phys: Array,
    phi_phys: Array,
    eta_phys: Array,
) -> tuple[Array, Array, Array]:
    """Apply unconfined additive post-step residual corrector to ``(R, phi, eta)`` outside Tier 0."""
    feats = jnp.stack([t_rel_days / 14.0, r_phys / 350.0, phi_phys, eta_phys], axis=-1)
    h = jnp.tanh(feats @ weights["w1"] + weights["b1"])
    delta = h @ weights["w2"] + weights["b2"]
    r_corr = r_phys + 350.0 * delta[:, 0]
    phi_corr = phi_phys + delta[:, 1]
    eta_corr = eta_phys + delta[:, 2]
    return r_corr, phi_corr, eta_corr


def fit_unconfined_corrector_on_summary(
    base_theta: Array,
    cfg: Spheroid2DConfig,
    summaries: tuple[DaySummary, ...],
    *,
    n_steps: int = 120,
    lr: float = 0.03,
    seed: int = 0,
) -> tuple[Array, dict[str, Array], dict[str, Any]]:
    """Train physics + unconfined post-step residual corrector jointly on ``summaries``."""
    days = np.array([float(s.day) for s in summaries], dtype=np.float64)
    t_init = float(days[0])
    t_rel = jnp.asarray(days - t_init, dtype=jnp.float64)
    total_days = float(days[-1] - t_init)
    step_idx = jnp.asarray(_day_step_indices(days, t_init, cfg.dt_macro_min), dtype=jnp.int32)
    r_init = float(summaries[0].mean_r_um)
    init_phi = float(summaries[0].mean_phi)
    init_eta = float(summaries[0].mean_eta)
    obs_r = jnp.asarray([s.mean_r_um for s in summaries], dtype=jnp.float64)
    obs_phi = jnp.asarray([s.mean_phi for s in summaries], dtype=jnp.float64)
    obs_eta = jnp.asarray([s.mean_eta for s in summaries], dtype=jnp.float64)

    # Phase A: compute exact frozen physics trajectory once, train unconfined corrector tightly,
    # then jointly polish (theta, weights) for 25 simulator steps so parameters & corrector co-adapt.
    w = init_poststep_corrector_weights(seed=seed)
    p0 = unpack_unconstrained(base_theta)
    _, obs0 = jax.jit(
        lambda p: simulate_spheroid_2d(
            p, cfg, r_init_um=r_init, total_days=total_days, init_phi=init_phi, init_eta=init_eta, use_remat=False
        )
    )(p0)
    r_p0 = obs0.r_area_um[step_idx]
    phi_p0 = obs0.phi[step_idx]
    eta_p0 = obs0.eta[step_idx]

    def warm_loss(weights: dict[str, Array]) -> Array:
        rc, pc, ec = apply_poststep_corrector(weights, t_rel, r_p0, phi_p0, eta_p0)
        mse = (
            jnp.mean(((rc - obs_r) / 350.0) ** 2) + jnp.mean((pc - obs_phi) ** 2) + jnp.mean((ec - obs_eta) ** 2)
        ) / 3.0
        return jnp.sqrt(mse + 1e-18)

    opt_w = optax.adam(lr)
    st_w = opt_w.init(w)
    vg_w = jax.jit(jax.value_and_grad(warm_loss))
    for _ in range(max(n_steps, 1)):
        _lv, gw = vg_w(w)
        upd, st_w = opt_w.update(gw, st_w, w)
        w = optax.apply_updates(w, upd)

    def joint_loss(pair: tuple[Array, dict[str, Array]]) -> Array:
        th, weights = pair
        _, obs = simulate_spheroid_2d(
            unpack_unconstrained(th),
            cfg,
            r_init_um=r_init,
            total_days=total_days,
            init_phi=init_phi,
            init_eta=init_eta,
            use_remat=True,
        )
        rc, pc, ec = apply_poststep_corrector(
            weights, t_rel, obs.r_area_um[step_idx], obs.phi[step_idx], obs.eta[step_idx]
        )
        mse = (
            jnp.mean(((rc - obs_r) / 350.0) ** 2) + jnp.mean((pc - obs_phi) ** 2) + jnp.mean((ec - obs_eta) ** 2)
        ) / 3.0
        return jnp.sqrt(mse + 1e-18)

    pair = (jnp.asarray(base_theta, dtype=jnp.float64), w)
    opt_j = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(0.015))
    st_j = opt_j.init(pair)
    vg_j = jax.jit(jax.value_and_grad(joint_loss))
    best_loss = float("inf")
    best_pair = pair
    for _ in range(25):
        lv, gp = vg_j(pair)
        lv_f = float(lv)
        if np.isfinite(lv_f) and lv_f < best_loss:
            best_loss = lv_f
            best_pair = pair
        upd, st_j = opt_j.update(gp, st_j, pair)
        pair = optax.apply_updates(pair, upd)

    th_best, w_best = best_pair
    _, obs_f = jax.jit(
        lambda p: simulate_spheroid_2d(
            p, cfg, r_init_um=r_init, total_days=total_days, init_phi=init_phi, init_eta=init_eta, use_remat=False
        )
    )(unpack_unconstrained(th_best))
    r_phys = np.asarray(obs_f.r_area_um[step_idx], dtype=np.float64)
    r_c, phi_c, eta_c = apply_poststep_corrector(
        w_best, t_rel, obs_f.r_area_um[step_idx], obs_f.phi[step_idx], obs_f.eta[step_idx]
    )
    r_c_np = np.asarray(r_c, dtype=np.float64)
    phi_c_np = np.asarray(phi_c, dtype=np.float64)
    eta_c_np = np.asarray(eta_c, dtype=np.float64)
    metrics = score_unconstrained_spheroid_rmse(r_c_np, phi_c_np, eta_c_np, summaries)
    # Fractional biomass created/destroyed outside Tier-0 lineage accounting: |R_corr^2 - R_phys^2| / R_phys^2
    mass_gap = np.abs(r_c_np**2 - r_phys**2) / np.maximum(r_phys**2, 1.0)
    return (
        th_best,
        w_best,
        {
            "metrics": metrics,
            "max_implied_tier0_biomass_gap": float(np.max(mass_gap)),
            "mean_implied_tier0_biomass_gap": float(np.mean(mass_gap)),
            "n_weights": int(sum(int(v.size) for v in w_best.values())),
            "predictions": {
                "days": days.tolist(),
                "r_um": r_c_np.tolist(),
                "phi": phi_c_np.tolist(),
                "eta": eta_c_np.tolist(),
                "r_phys_um": r_phys.tolist(),
            },
        },
    )


def evaluate_poststep_corrector_zero_refit(
    theta: Array,
    weights: dict[str, Array],
    cfg: Spheroid2DConfig,
    summaries: tuple[DaySummary, ...],
) -> dict[str, Any]:
    """Evaluate a frozen unconfined post-step corrector zero-refit on ``summaries``."""
    days = np.array([float(s.day) for s in summaries], dtype=np.float64)
    t_init = float(days[0])
    t_rel = jnp.asarray(days - t_init, dtype=jnp.float64)
    total_days = float(days[-1] - t_init)
    step_idx = jnp.asarray(_day_step_indices(days, t_init, cfg.dt_macro_min), dtype=jnp.int32)
    r_init = float(summaries[0].mean_r_um)
    init_phi = float(summaries[0].mean_phi)
    init_eta = float(summaries[0].mean_eta)

    _, obs = jax.jit(
        lambda p: simulate_spheroid_2d(
            p, cfg, r_init_um=r_init, total_days=total_days, init_phi=init_phi, init_eta=init_eta, use_remat=False
        )
    )(unpack_unconstrained(theta))
    r_phys = np.asarray(obs.r_area_um[step_idx], dtype=np.float64)
    rc, pc, ec = apply_poststep_corrector(weights, t_rel, obs.r_area_um[step_idx], obs.phi[step_idx], obs.eta[step_idx])
    rc_np = np.asarray(rc, dtype=np.float64)
    pc_np = np.asarray(pc, dtype=np.float64)
    ec_np = np.asarray(ec, dtype=np.float64)
    metrics = score_unconstrained_spheroid_rmse(rc_np, pc_np, ec_np, summaries)
    mass_gap = np.abs(rc_np**2 - r_phys**2) / np.maximum(r_phys**2, 1.0)
    return {
        "metrics": metrics,
        "max_implied_tier0_biomass_gap": float(np.max(mass_gap)),
        "mean_implied_tier0_biomass_gap": float(np.mean(mass_gap)),
        "predictions": {
            "days": days.tolist(),
            "r_um": rc_np.tolist(),
            "phi": pc_np.tolist(),
            "eta": ec_np.tolist(),
        },
    }


def run_exp_c1_historical_confinement(
    cfg: Spheroid2DConfig,
    building_summary: tuple[DaySummary, ...],
    confined_theta: Array,
    *,
    synth_train_summary: tuple[DaySummary, ...],
    synth_oos_summary: tuple[DaySummary, ...],
    n_unlocked_steps: int = 35,
) -> dict[str, Any]:
    """Run Exp C1: Browning Historical Confinement Ablation across 3 regimes."""
    t0 = time.perf_counter()
    days = np.array([float(s.day) for s in building_summary], dtype=np.float64)
    t_init = float(days[0])
    total_days = float(days[-1] - t_init)
    step_idx = jnp.asarray(_day_step_indices(days, t_init, cfg.dt_macro_min), dtype=jnp.int32)
    r_init = float(building_summary[0].mean_r_um)
    init_phi = float(building_summary[0].mean_phi)
    init_eta = float(building_summary[0].mean_eta)
    obs_r = jnp.asarray([s.mean_r_um for s in building_summary], dtype=jnp.float64)
    obs_phi = jnp.asarray([s.mean_phi for s in building_summary], dtype=jnp.float64)
    obs_eta = jnp.asarray([s.mean_eta for s in building_summary], dtype=jnp.float64)

    # 1. Confined MADS baseline (frozen Building MAP)
    _, obs_conf = jax.jit(
        lambda p: simulate_spheroid_2d(
            p, cfg, r_init_um=r_init, total_days=total_days, init_phi=init_phi, init_eta=init_eta, use_remat=False
        )
    )(unpack_unconstrained(confined_theta))
    conf_metrics = score_spheroid_rmse(
        np.asarray(obs_conf.r_area_um[step_idx]),
        np.asarray(obs_conf.phi[step_idx]),
        np.asarray(obs_conf.eta[step_idx]),
        building_summary,
    )

    # 2. Unlocked Smoothing Temperatures (tau_o2 in [0.1, 2.5], tau_relay in [0.005, 0.125] = 5x!)
    tau_o2_lo, tau_o2_hi = 0.10, 2.50
    tau_rel_lo, tau_rel_hi = 0.005, 0.125

    def unlocked_res(z7: Array) -> Array:
        p = unpack_unconstrained(z7[:5])
        tau_o2 = _biject_scalar(z7[5], tau_o2_lo, tau_o2_hi)
        tau_rel = _biject_scalar(z7[6], tau_rel_lo, tau_rel_hi)
        _, obs = simulate_spheroid_unlocked_temp(
            p, tau_o2, tau_rel, cfg, r_init, total_days, init_phi=init_phi, init_eta=init_eta, use_remat=False
        )
        inv_s = 1.0 / np.sqrt(3.0 * len(days))
        return jnp.concatenate(
            [
                inv_s * (obs.r_area_um[step_idx] - obs_r) / 350.0,
                inv_s * (obs.phi[step_idx] - obs_phi),
                inv_s * (obs.eta[step_idx] - obs_eta),
            ]
        )

    eye7 = jnp.eye(7, dtype=jnp.float64)

    def _rj7(z: Array) -> tuple[Array, Array]:
        pr, ta = jax.vmap(lambda e: jax.jvp(unlocked_res, (z,), (e,)))(eye7)
        return pr[0], ta.T

    rj7_jit = jax.jit(_rj7)
    res7_jit = jax.jit(unlocked_res)

    u_tau_o2_0 = _inv_biject_scalar(cfg.tau_o2_mmhg, tau_o2_lo, tau_o2_hi)
    u_tau_rel_0 = _inv_biject_scalar(0.025, tau_rel_lo, tau_rel_hi)
    z_cur = np.concatenate([np.asarray(confined_theta, dtype=np.float64), np.array([u_tau_o2_0, u_tau_rel_0])])
    r_c, j_c = rj7_jit(jnp.asarray(z_cur, dtype=jnp.float64))
    r_np = np.asarray(r_c, dtype=np.float64)
    j_np = np.asarray(j_c, dtype=np.float64)
    cur_l = float(np.sqrt(np.sum(r_np * r_np) + 1e-18))
    lam = 1e-2
    for _ in range(n_unlocked_steps):
        g = j_np.T @ r_np
        jtj = j_np.T @ j_np
        diag = np.maximum(np.diag(jtj), 1e-3)
        try:
            delta = -np.linalg.solve(jtj + lam * np.diag(diag) + 1e-4 * np.eye(7), g)
        except np.linalg.LinAlgError:
            delta = -0.05 * g / max(float(np.linalg.norm(g)), 1e-6)
        z_try = np.clip(z_cur + np.clip(delta, -0.8, 0.8), -7.0, 7.0)
        r_try = np.asarray(res7_jit(jnp.asarray(z_try, dtype=jnp.float64)), dtype=np.float64)
        l_try = float(np.sqrt(np.sum(r_try * r_try) + 1e-18)) if np.all(np.isfinite(r_try)) else float("inf")
        if l_try < cur_l:
            z_cur = z_try
            cur_l = l_try
            lam = max(lam / 3.0, 1e-6)
            r_c, j_c = rj7_jit(jnp.asarray(z_cur, dtype=jnp.float64))
            r_np = np.asarray(r_c, dtype=np.float64)
            j_np = np.asarray(j_c, dtype=np.float64)
        else:
            lam = min(lam * 3.0, 1e4)

    tau_o2_opt = float(_biject_scalar(jnp.asarray(z_cur[5]), tau_o2_lo, tau_o2_hi))
    tau_rel_opt = float(_biject_scalar(jnp.asarray(z_cur[6]), tau_rel_lo, tau_rel_hi))
    p_unlocked = unpack_unconstrained(jnp.asarray(z_cur[:5], dtype=jnp.float64))
    _, obs_unl_perc = jax.jit(
        lambda: simulate_spheroid_unlocked_temp(
            p_unlocked,
            jnp.asarray(tau_o2_opt, dtype=jnp.float64),
            jnp.asarray(tau_rel_opt, dtype=jnp.float64),
            cfg,
            r_init,
            total_days,
            init_phi=init_phi,
            init_eta=init_eta,
            use_remat=False,
        )
    )()
    _, obs_unl_true = jax.jit(
        lambda p: simulate_spheroid_2d(
            p, cfg, r_init_um=r_init, total_days=total_days, init_phi=init_phi, init_eta=init_eta, use_remat=False
        )
    )(p_unlocked)
    unl_perc_metrics = score_spheroid_rmse(
        np.asarray(obs_unl_perc.r_area_um[step_idx]),
        np.asarray(obs_unl_perc.phi[step_idx]),
        np.asarray(obs_unl_perc.eta[step_idx]),
        building_summary,
    )
    unl_true_metrics = score_spheroid_rmse(
        np.asarray(obs_unl_true.r_area_um[step_idx]),
        np.asarray(obs_unl_true.phi[step_idx]),
        np.asarray(obs_unl_true.eta[step_idx]),
        building_summary,
    )

    # 3. Unconfined Post-Step Residual Corrector (outside Tier 0!)
    th_unc, w_unc, unc_build = fit_unconfined_corrector_on_summary(
        confined_theta, cfg, building_summary, n_steps=180, lr=0.03, seed=2026
    )

    # 4. Zero-refit Synthetic Outside-Menu Transfer Comparison (R_init 217 -> 165 um; ZERO Checking looks!)
    th_synth_unc, w_synth_unc, synth_train_unc = fit_unconfined_corrector_on_summary(
        confined_theta, cfg, synth_train_summary, n_steps=160, lr=0.03, seed=7
    )
    synth_oos_unc = evaluate_poststep_corrector_zero_refit(th_synth_unc, w_synth_unc, cfg, synth_oos_summary)

    # Confined MADS evaluated on the exact same synthetic OOS summary (fit confined 5D on synth_train)
    s_days = np.array([float(s.day) for s in synth_train_summary], dtype=np.float64)
    s_t0 = float(s_days[0])
    s_tot = float(s_days[-1] - s_t0)
    s_idx = jnp.asarray(_day_step_indices(s_days, s_t0, cfg.dt_macro_min), dtype=jnp.int32)
    s_r0 = float(synth_train_summary[0].mean_r_um)
    s_ip = float(synth_train_summary[0].mean_phi)
    s_ie = float(synth_train_summary[0].mean_eta)
    s_or = jnp.asarray([s.mean_r_um for s in synth_train_summary], dtype=jnp.float64)
    s_op = jnp.asarray([s.mean_phi for s in synth_train_summary], dtype=jnp.float64)
    s_oe = jnp.asarray([s.mean_eta for s in synth_train_summary], dtype=jnp.float64)

    def _s_res(th: Array) -> Array:
        _, ob = simulate_spheroid_2d(
            unpack_unconstrained(th),
            cfg,
            r_init_um=s_r0,
            total_days=s_tot,
            init_phi=s_ip,
            init_eta=s_ie,
            use_remat=False,
        )
        inv_s = 1.0 / np.sqrt(3.0 * len(s_days))
        return jnp.concatenate(
            [
                inv_s * (ob.r_area_um[s_idx] - s_or) / 350.0,
                inv_s * (ob.phi[s_idx] - s_op),
                inv_s * (ob.eta[s_idx] - s_oe),
            ]
        )

    eye5 = jnp.eye(5, dtype=jnp.float64)
    s_rj = jax.jit(lambda th: jax.vmap(lambda e: jax.jvp(_s_res, (th,), (e,)))(eye5))
    s_res_j = jax.jit(_s_res)
    th_sc = np.asarray(confined_theta, dtype=np.float64).copy()
    pr_s, ta_s = s_rj(jnp.asarray(th_sc, dtype=jnp.float64))
    rs_np, js_np = np.asarray(pr_s[0], dtype=np.float64), np.asarray(ta_s.T, dtype=np.float64)
    cur_ls = float(np.sqrt(np.sum(rs_np * rs_np) + 1e-18))
    lam_s = 1e-2
    for _ in range(25):
        g = js_np.T @ rs_np
        jtj = js_np.T @ js_np
        diag = np.maximum(np.diag(jtj), 1e-3)
        delta = -np.linalg.solve(jtj + lam_s * np.diag(diag) + 1e-4 * np.eye(5), g)
        th_try = np.clip(th_sc + np.clip(delta, -0.8, 0.8), -7.0, 7.0)
        r_try = np.asarray(s_res_j(jnp.asarray(th_try, dtype=jnp.float64)), dtype=np.float64)
        l_try = float(np.sqrt(np.sum(r_try * r_try) + 1e-18)) if np.all(np.isfinite(r_try)) else float("inf")
        if l_try < cur_ls:
            th_sc = th_try
            cur_ls = l_try
            lam_s = max(lam_s / 3.0, 1e-6)
            pr_s, ta_s = s_rj(jnp.asarray(th_sc, dtype=jnp.float64))
            rs_np, js_np = np.asarray(pr_s[0], dtype=np.float64), np.asarray(ta_s.T, dtype=np.float64)
        else:
            lam_s = min(lam_s * 3.0, 1e4)

    oos_days = np.array([float(s.day) for s in synth_oos_summary], dtype=np.float64)
    oos_t0 = float(oos_days[0])
    oos_tot = float(oos_days[-1] - oos_t0)
    oos_idx = _day_step_indices(oos_days, oos_t0, cfg.dt_macro_min)
    _, obs_sc_oos = jax.jit(
        lambda p: simulate_spheroid_2d(
            p,
            cfg,
            r_init_um=float(synth_oos_summary[0].mean_r_um),
            total_days=oos_tot,
            init_phi=float(synth_oos_summary[0].mean_phi),
            init_eta=float(synth_oos_summary[0].mean_eta),
            use_remat=False,
        )
    )(unpack_unconstrained(jnp.asarray(th_sc, dtype=jnp.float64)))
    synth_oos_conf = score_spheroid_rmse(
        np.asarray(obs_sc_oos.r_area_um[oos_idx]),
        np.asarray(obs_sc_oos.phi[oos_idx]),
        np.asarray(obs_sc_oos.eta[oos_idx]),
        synth_oos_summary,
    )

    return {
        "experiment": "Exp C1: Browning Historical Confinement Ablation (Mirror of French Table 5)",
        "locked_splits_opened": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "regimes": {
            "confined_mads": {
                "building_metrics": conf_metrics,
                "max_rel_lineage_residual": float(jnp.max(obs_conf.rel_lineage_residual)),
                "max_o2_ledger_residual": float(jnp.max(obs_conf.o2_ledger_residual)),
                "max_implied_tier0_biomass_gap": 0.0,
                "ordering_violations": 0,
                "synthetic_oos_metrics": synth_oos_conf,
            },
            "unlocked_temp": {
                "tau_o2_default_mmhg": cfg.tau_o2_mmhg,
                "tau_o2_learned_mmhg": tau_o2_opt,
                "tau_o2_drift_factor": round(tau_o2_opt / cfg.tau_o2_mmhg, 4),
                "tau_relay_default": 0.025,
                "tau_relay_learned": tau_rel_opt,
                "tau_relay_drift_factor": round(tau_rel_opt / 0.025, 4),
                "building_perceived_metrics": unl_perc_metrics,
                "building_true_fixed_temp_metrics": unl_true_metrics,
                "perceived_vs_true_nrmse_gap_pct": round(
                    100.0
                    * (unl_true_metrics["composite_nrmse"] - unl_perc_metrics["composite_nrmse"])
                    / max(unl_true_metrics["composite_nrmse"], 1e-12),
                    3,
                ),
                "max_rel_lineage_residual": float(jnp.max(obs_unl_perc.rel_lineage_residual)),
                "theta_learned": z_cur[:5].tolist(),
            },
            "unconfined_corrector": {
                "building_metrics": unc_build["metrics"],
                "building_nrmse_reduction_vs_confined_pct": round(
                    100.0
                    * (unc_build["metrics"]["composite_nrmse"] - conf_metrics["composite_nrmse"])
                    / max(conf_metrics["composite_nrmse"], 1e-12),
                    3,
                ),
                "max_implied_tier0_biomass_gap": unc_build["max_implied_tier0_biomass_gap"],
                "mean_implied_tier0_biomass_gap": unc_build["mean_implied_tier0_biomass_gap"],
                "n_weights": unc_build["n_weights"],
                "synthetic_train_metrics": synth_train_unc["metrics"],
                "synthetic_oos_metrics": synth_oos_unc["metrics"],
                "synthetic_oos_max_biomass_gap": synth_oos_unc["max_implied_tier0_biomass_gap"],
            },
        },
        "frozen_unconfined_corrector_artifact": {
            "theta": [float(v) for v in np.asarray(th_unc, dtype=np.float64)],
            "weights": {k: np.asarray(v, dtype=np.float64).tolist() for k, v in w_unc.items()},
        },
    }


# =============================================================================
# Exp C2: Counterfactual Ozik Immunotherapy Confinement Ablation (Table 6 Twin)
# =============================================================================


def _ozik_step_configurable(
    state: CancerImmune2DState,
    params: Ozik6DParams,
    cfg: CancerImmune2DConfig,
    statics: dict[str, Array | float],
    *,
    contact_width_um: Array,
    tau_onco: Array,
    leak_rate_per_min: Array,
    pinn_slack: Array,
) -> tuple[CancerImmune2DState, CancerImmune2DObs]:
    """Configurable Ozik immune step for confinement ablations (nests frozen when defaults=0)."""
    bp = PHYSICELL_BIOPHYSICS
    ci = CANCER_IMMUNE_2D_DEFAULTS
    onco = statics["oncoprotein"]
    ax_o2, ay_o2 = statics["ax_o2"], statics["ay_o2"]
    ax_ch, ay_ch = statics["ax_ch"], statics["ay_ch"]
    assert isinstance(onco, jax.Array)
    assert isinstance(ax_o2, jax.Array) and isinstance(ay_o2, jax.Array)
    assert isinstance(ax_ch, jax.Array) and isinstance(ay_ch, jax.Array)
    t_radius = float(statics["t_radius"])
    t_vol = float(statics["t_vol"])
    i_vol = float(statics["i_vol"])

    t_o2_w = state.t_live + bp.o2_dead_relative_uptake * (state.t_apop + state.t_necr)
    t_chem_w = state.t_live + state.t_apop + state.t_necr
    i_alive = state.i_free + state.i_docked
    i_o2_w = i_alive + bp.o2_dead_relative_uptake * state.i_apop

    t_vols = jnp.full((cfg.n_tumour,), t_vol, dtype=jnp.float64)
    i_vols = jnp.full((cfg.n_immune,), i_vol, dtype=jnp.float64)
    t_zeros = jnp.zeros((cfg.n_tumour,), dtype=jnp.float64)
    i_zeros = jnp.zeros((cfg.n_immune,), dtype=jnp.float64)
    t_o2_sat = jnp.full((cfg.n_tumour,), bp.o2_boundary_mmhg, dtype=jnp.float64)
    i_o2_sat = jnp.full((cfg.n_immune,), bp.o2_boundary_mmhg, dtype=jnp.float64)
    t_o2_upt = jnp.full((cfg.n_tumour,), bp.o2_cancer_uptake_per_min, dtype=jnp.float64)
    i_o2_upt = jnp.full((cfg.n_immune,), bp.o2_cancer_uptake_per_min * bp.o2_immune_relative_uptake, dtype=jnp.float64)
    t_ch_sec = jnp.full((cfg.n_tumour,), ci.chemokine_secretion_rate_per_min, dtype=jnp.float64)
    t_ch_sat = jnp.full((cfg.n_tumour,), ci.chemokine_saturation_density, dtype=jnp.float64)

    s_o2_t, st_o2_t, u_o2_t = accumulate_cell_rates_2d(
        (cfg.nx, cfg.ny),
        state.tumour_pos,
        t_vols,
        t_o2_w,
        t_zeros,
        t_o2_sat,
        t_o2_upt,
        dt=cfg.dt_biofvm_min,
        x_min=cfg.x_min,
        y_min=cfg.y_min,
        dx=cfg.dx_um,
        voxel_volume=cfg.voxel_volume_um3,
        bilinear=True,
        skip_secretion=True,
    )
    s_o2_i, st_o2_i, u_o2_i = accumulate_cell_rates_2d(
        (cfg.nx, cfg.ny),
        state.immune_pos,
        i_vols,
        i_o2_w,
        i_zeros,
        i_o2_sat,
        i_o2_upt,
        dt=cfg.dt_biofvm_min,
        x_min=cfg.x_min,
        y_min=cfg.y_min,
        dx=cfg.dx_um,
        voxel_volume=cfg.voxel_volume_um3,
        bilinear=True,
        skip_secretion=True,
    )
    s_o2, st_o2, u_o2 = s_o2_t + s_o2_i, st_o2_t + st_o2_i, u_o2_t + u_o2_i
    s_ch, st_ch, u_ch = accumulate_cell_rates_2d(
        (cfg.nx, cfg.ny),
        state.tumour_pos,
        t_vols,
        t_chem_w,
        t_ch_sec,
        t_ch_sat,
        t_zeros,
        dt=cfg.dt_biofvm_min,
        x_min=cfg.x_min,
        y_min=cfg.y_min,
        dx=cfg.dx_um,
        voxel_volume=cfg.voxel_volume_um3,
        bilinear=True,
        skip_uptake=True,
    )

    def bio_sub(carry: tuple[Array, Array], _u: None) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
        o2_c, ch_c = carry
        o2_c, _, _, o2_led = biofvm_reaction_step_grid_2d(o2_c, s_o2, st_o2, u_o2, voxel_volume=cfg.voxel_volume_um3)
        o2_c = biofvm_diffusion_decay_step_fast_2d(
            o2_c, ax_o2, ay_o2, dirichlet_value=bp.o2_boundary_mmhg, dirichlet_enabled=True
        )
        ch_c, _, _, ch_led = biofvm_reaction_step_grid_2d(ch_c, s_ch, st_ch, u_ch, voxel_volume=cfg.voxel_volume_um3)
        ch_c = biofvm_diffusion_decay_step_fast_2d(ch_c, ax_ch, ay_ch, dirichlet_value=0.0, dirichlet_enabled=False)
        return (o2_c, ch_c), (o2_led, ch_led)

    (o2_next, ch_next), (o2_led_hist, ch_led_hist) = jax.lax.scan(
        bio_sub, (state.o2_grid, state.chem_grid), None, length=cfg.n_biofvm_substeps
    )
    po2_t = sample_field_bilinear_2d(o2_next, state.tumour_pos, x_min=cfg.x_min, y_min=cfg.y_min, dx=cfg.dx_um)
    gch_x, gch_y = compute_gradients_2d(ch_next, dx=cfg.dx_um)
    grad_i_x = sample_field_bilinear_2d(gch_x, state.immune_pos, x_min=cfg.x_min, y_min=cfg.y_min, dx=cfg.dx_um)
    grad_i_y = sample_field_bilinear_2d(gch_y, state.immune_pos, x_min=cfg.x_min, y_min=cfg.y_min, dx=cfg.dx_um)

    dt = cfg.dt_macro_min
    diff_it = state.tumour_pos[None, :, :] - state.immune_pos[:, None, :]
    dist_it = jnp.sqrt(jnp.sum(diff_it * diff_it, axis=-1) + 1e-10)
    r_attach = ci.max_attachment_distance_um + max(0.0, t_radius - bp.cell_radius_um)
    k_contact = jax.nn.sigmoid((r_attach - dist_it) / contact_width_um)

    denom_onco = jnp.maximum(ci.oncoprotein_saturation - params.oncoprotein_threshold, 0.1)
    antigen_t = _ci_smooth_clip01((onco - params.oncoprotein_threshold) / denom_onco, tau_onco / denom_onco)

    raw_aff = k_contact * (state.t_live * antigen_t)[None, :]
    aff_sum_j = jnp.sum(raw_aff, axis=1)
    dock_alloc = raw_aff / (aff_sum_j[:, None] + 1e-6)
    attach_matrix = state.i_docked[:, None] * dock_alloc

    r_att = params.immune_attachment_rate * aff_sum_j
    r_det = 1.0 / jnp.maximum(params.immune_attachment_lifetime, 1.0)
    r_i_apop = params.immune_apoptosis_rate

    phi_free = _ci_phi1((r_att + r_i_apop) * dt)
    free_to_dock = state.i_free * (r_att * dt) * phi_free
    free_to_apop = state.i_free * (r_i_apop * dt) * phi_free

    phi_dock = _ci_phi1((r_det + r_i_apop) * dt)
    dock_to_free = state.i_docked * (r_det * dt) * phi_dock
    dock_to_apop = state.i_docked * (r_i_apop * dt) * phi_dock

    f_i_clear = -jnp.expm1(-dt / bp.apoptosis_duration_min)
    i_apop_clr = state.i_apop * f_i_clear

    i_free_next = state.i_free * jnp.exp(-(r_att + r_i_apop) * dt) + dock_to_free
    i_docked_next = state.i_docked * jnp.exp(-(r_det + r_i_apop) * dt) + free_to_dock
    i_apop_next = state.i_apop * jnp.exp(-dt / bp.apoptosis_duration_min) + free_to_apop + dock_to_apop
    i_cleared_next = state.i_cleared + i_apop_clr

    i_scale = float(statics["i_scale"]) / float(statics["area_scale"])
    r_kill_t = params.immune_kill_rate * antigen_t * jnp.sum(attach_matrix, axis=0) * i_scale

    o2_th = bp.o2_proliferation_threshold_mmhg
    o2_sat = bp.o2_proliferation_saturation_physioxic_mmhg
    m_p = _ci_smooth_clip01((po2_t - o2_th) / (o2_sat - o2_th), cfg.tau_o2_mmhg / (o2_sat - o2_th))
    m_n = _ci_smooth_clip01(
        (bp.o2_necrosis_threshold_mmhg - po2_t) / (bp.o2_necrosis_threshold_mmhg - bp.o2_necrosis_max_mmhg),
        cfg.tau_o2_mmhg / (bp.o2_necrosis_threshold_mmhg - bp.o2_necrosis_max_mmhg),
    )

    cap_factor = jax.nn.sigmoid((3.5 - state.t_live) / 0.4)
    dm_birth = state.t_live * jnp.expm1(bp.live_division_rate_per_min * onco * m_p * cap_factor * dt)
    t_live_grown = state.t_live + dm_birth

    r_t_apop = bp.cancer_apoptosis_rate_pc4_per_min + r_kill_t
    r_t_necr = bp.max_necrosis_rate_per_min * m_n
    phi_t = _ci_phi1((r_t_apop + r_t_necr) * dt)
    t_to_apop = t_live_grown * (r_t_apop * dt) * phi_t
    t_to_necr = t_live_grown * (r_t_necr * dt) * phi_t

    f_t_apop_clr = -jnp.expm1(-dt / bp.apoptosis_duration_min)
    f_t_necr_clr = -jnp.expm1(-dt / bp.necrosis_lysed_duration_min)
    t_apop_clr = state.t_apop * f_t_apop_clr
    t_necr_clr = state.t_necr * f_t_necr_clr

    # Unconfined mass leak (leak_rate_per_min > 0) and/or soft PINN slack (pinn_slack != 0):
    # Deletes live tumour biomass WITHOUT crediting t_apop, t_necr, or t_cleared -> breaks Tier 0!
    t_live_conserved = t_live_grown * jnp.exp(-(r_t_apop + r_t_necr) * dt)
    t_live_next = t_live_conserved * jnp.exp(-leak_rate_per_min * dt - pinn_slack)
    t_apop_next = state.t_apop * jnp.exp(-dt / bp.apoptosis_duration_min) + t_to_apop
    t_necr_next = state.t_necr * jnp.exp(-dt / bp.necrosis_lysed_duration_min) + t_to_necr
    t_cleared_next = state.t_cleared + t_apop_clr + t_necr_clr
    cum_birth_next = state.cum_tumour_birth + jnp.sum(dm_birth)

    grad_vec = jnp.stack([grad_i_x, grad_i_y], axis=-1)
    grad_norm = jnp.sqrt(jnp.sum(grad_vec * grad_vec, axis=-1, keepdims=True) + 1e-14)
    chem_dir = grad_vec / grad_norm
    alpha_p = -jnp.expm1(-dt / ci.immune_persistence_time_min)
    mot_dir_next = (1.0 - alpha_p) * state.immune_mot_dir + alpha_p * params.immune_migration_bias * chem_dir
    bound_x_lo = cfg.x_min + cfg.dx_um
    bound_x_hi = cfg.x_max - cfg.dx_um
    bound_y_lo = cfg.y_min + cfg.dx_um
    bound_y_hi = cfg.y_max - cfg.dx_um
    bound_lo_xy = jnp.asarray([bound_x_lo, bound_y_lo], dtype=jnp.float64)
    bound_hi_xy = jnp.asarray([bound_x_hi, bound_y_hi], dtype=jnp.float64)
    t_solid = state.t_live + state.t_apop + state.t_necr
    free_ratio = state.i_free / (state.i_free + state.i_docked + 1e-12)
    n_chemo_sub = max(round(dt / 15.0), 1)
    dt_chemo = dt / float(n_chemo_sub)

    def chemo_sub(ip_cur: Array, _u: None) -> tuple[Array, None]:
        diff_sub = state.tumour_pos[None, :, :] - ip_cur[:, None, :]
        dist_sub = jnp.sqrt(jnp.sum(diff_sub * diff_sub, axis=-1) + 1e-10)
        solid_sub = jnp.sum(jax.nn.sigmoid((r_attach - dist_sub) / contact_width_um) * t_solid[None, :], axis=1)
        in_contact_sub = jax.nn.sigmoid((solid_sub - 0.5) / 0.15)
        gx_c = sample_field_bilinear_2d(gch_x, ip_cur, x_min=cfg.x_min, y_min=cfg.y_min, dx=cfg.dx_um)
        gy_c = sample_field_bilinear_2d(gch_y, ip_cur, x_min=cfg.x_min, y_min=cfg.y_min, dx=cfg.dx_um)
        gv = jnp.stack([gx_c, gy_c], axis=-1)
        gn = jnp.sqrt(jnp.sum(gv * gv, axis=-1, keepdims=True) + 1e-14)
        step_dir = (1.0 - alpha_p) * state.immune_mot_dir + alpha_p * params.immune_migration_bias * (gv / gn)
        v_step = ci.immune_migration_speed_um_per_min * (free_ratio * (1.0 - in_contact_sub))[:, None] * step_dir
        return _smooth_box(ip_cur + dt_chemo * v_step, bound_lo_xy, bound_hi_xy, width=2.0), None

    ip_drifted, _ = jax.lax.scan(chemo_sub, state.immune_pos, None, length=n_chemo_sub)

    t_mass_tot = t_live_next + t_apop_next + t_necr_next
    t_rad_eff = 0.15 + 0.03 * jax.nn.softplus((t_mass_tot - 0.15) / 0.03)
    t_rad_vec = t_radius * jnp.sqrt(t_rad_eff)
    t_alive_w = t_mass_tot / (t_mass_tot + 0.05)
    t_crep = jnp.full((cfg.n_tumour,), bp.cell_cell_repulsion_strength_um_per_min, dtype=jnp.float64)
    t_cadh = jnp.full((cfg.n_tumour,), bp.cell_cell_adhesion_strength_um_per_min, dtype=jnp.float64)
    i_rad_vec = jnp.full((cfg.n_immune,), bp.cell_radius_um, dtype=jnp.float64)

    def mech_sub(carry: tuple[Array, Array, Array, Array], _u: None) -> tuple[tuple[Array, Array, Array, Array], None]:
        tp, tvp, ip, ivp = carry
        vt_pair, _ = pairwise_mechanics_velocity_2d(
            tp, t_rad_vec, t_alive_w, t_crep, t_cadh, rel_max_adh_dist=bp.relative_maximum_adhesion_distance
        )
        vt_wall = smooth_virtual_wall_velocity_2d(
            tp, t_rad_vec, x_min=bound_x_lo, x_max=bound_x_hi, y_min=bound_y_lo, y_max=bound_y_hi
        )
        vt_dock, vi_dock = elastic_docking_velocity_2d(
            tp, ip, attach_matrix, elastic_coeff=ci.elastic_coefficient_per_min
        )
        vi_wall = smooth_virtual_wall_velocity_2d(
            ip, i_rad_vec, x_min=bound_x_lo, x_max=bound_x_hi, y_min=bound_y_lo, y_max=bound_y_hi
        )
        tp_n, tvp_n = adams_bashforth_position_step_2d(tp, vt_pair + vt_wall + vt_dock, tvp, dt=cfg.dt_mech_min)
        ip_n, ivp_n = adams_bashforth_position_step_2d(ip, vi_dock + vi_wall, ivp, dt=cfg.dt_mech_min)
        return (tp_n, tvp_n, ip_n, ivp_n), None

    (tp_next, tvp_next, ip_next, ivp_next), _ = jax.lax.scan(
        mech_sub,
        (state.tumour_pos, state.tumour_prev_vel, ip_drifted, state.immune_prev_vel),
        None,
        length=cfg.n_mech_substeps,
    )
    ns = CancerImmune2DState(
        o2_grid=o2_next,
        chem_grid=ch_next,
        tumour_pos=tp_next,
        tumour_prev_vel=tvp_next,
        t_live=t_live_next,
        t_apop=t_apop_next,
        t_necr=t_necr_next,
        t_cleared=t_cleared_next,
        immune_pos=ip_next,
        immune_prev_vel=ivp_next,
        immune_mot_dir=mot_dir_next,
        i_free=i_free_next,
        i_docked=i_docked_next,
        i_apop=i_apop_next,
        i_cleared=i_cleared_next,
        cum_tumour_birth=cum_birth_next,
    )
    return ns, _obs_from_state(ns, statics, o2_led=jnp.max(o2_led_hist), chem_led=jnp.max(ch_led_hist))


def run_exp_c2_counterfactual_confinement(
    cfg: CancerImmune2DConfig,
    *,
    n_steps: int = 55,
    lr: float = 0.22,
    lambda_tox: float = 4.5,
) -> dict[str, Any]:
    """Run Exp C2: Counterfactual Ozik Immunotherapy Confinement Ablation (French Table 6 Twin).

    Optimizes therapy ``d1..d6`` under a clinical tumour-control + toxicity-cost objective across
    4 confinement regimes, then scores EVERY regime's optimized therapy inside the EXACT frozen
    conserved fixed-temperature PhysiCell simulator to detect phantom cures that relapse.
    """
    t0 = time.perf_counter()
    state_d14, statics = jax.jit(lambda: simulate_ozik_day14_checkpoint(cfg, seed=0))()
    jax.block_until_ready(state_d14)
    n_imm = round(cfg.immune_days * 24.0 * 60.0 / cfg.dt_macro_min)

    th_evade = pack_ozik_unconstrained(hard_evasion_ozik_params())
    u_safe = jax.nn.sigmoid(th_evade)

    def therapy_toxicity(theta6: Array) -> Array:
        u = jax.nn.sigmoid(theta6)
        return jnp.mean((u - u_safe) ** 2)

    def true_eval(theta6: Array) -> tuple[Array, CancerImmune2DObs]:
        p = unpack_ozik_unconstrained(theta6)
        _, obs = simulate_ozik_immune_phase(p, state_d14, cfg, statics, use_remat=False)
        tot_loss = jnp.log1p(obs.live_tumour_count[-1]) + lambda_tox * therapy_toxicity(theta6)
        return tot_loss, obs

    true_eval_jit = jax.jit(true_eval)
    init_loss, init_obs = true_eval_jit(th_evade)

    def _run_sim(
        theta6: Array, contact_w: Array, tau_onco: Array, leak_rate: Array, slack_vec: Array, *, use_remat: bool = True
    ) -> CancerImmune2DObs:
        p = unpack_ozik_unconstrained(theta6)

        def step_fn(st: CancerImmune2DState, sl: Array) -> tuple[CancerImmune2DState, CancerImmune2DObs]:
            return _ozik_step_configurable(
                st,
                p,
                cfg,
                statics,
                contact_width_um=contact_w,
                tau_onco=tau_onco,
                leak_rate_per_min=leak_rate,
                pinn_slack=sl,
            )

        if use_remat:
            step_fn = jax.checkpoint(step_fn)
        _, obs_tr = jax.lax.scan(step_fn, state_d14, slack_vec)
        return obs_tr

    zero = jnp.asarray(0.0, dtype=jnp.float64)
    zeros_n = jnp.zeros((n_imm,), dtype=jnp.float64)

    def _optimize(loss_fn, x0: Array, steps: int = n_steps) -> tuple[Array, float]:
        vg = jax.jit(jax.value_and_grad(loss_fn))
        sched = optax.cosine_decay_schedule(init_value=lr, decay_steps=max(steps, 1), alpha=0.05)
        opt = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(sched))
        st = opt.init(x0)
        x = x0
        best_v = float("inf")
        best_x = x0
        for _ in range(steps):
            v, g = vg(x)
            vf = float(v)
            if not (np.isfinite(vf) and bool(jnp.all(jnp.isfinite(g)))):
                raise ValueError(f"Non-finite loss/grad in Exp C2: loss={vf}")
            if vf < best_v:
                best_v = vf
                best_x = x
            upd, st = opt.update(g, st, x)
            x = optax.apply_updates(x, upd)
        vf_end = float(loss_fn(x))
        if np.isfinite(vf_end) and vf_end < best_v:
            best_v = vf_end
            best_x = x
        return best_x, best_v

    # Regime 1: Confined MADS (fixed contact_width=4.0, tau_onco=0.05, exact Tier-0)
    def loss_confined(th6: Array) -> Array:
        obs = _run_sim(
            th6,
            jnp.asarray(cfg.contact_width_um, dtype=jnp.float64),
            jnp.asarray(cfg.tau_onco, dtype=jnp.float64),
            zero,
            zeros_n,
            use_remat=True,
        )
        return jnp.log1p(obs.live_tumour_count[-1]) + lambda_tox * therapy_toxicity(th6)

    th_conf, _ = _optimize(loss_confined, th_evade)

    # Regime 2: Unlocked Smoothing Temperatures (5x bound on contact_width_um & tau_onco)
    cw_lo, cw_hi = 1.0, 20.0  # 5x default 4.0 um
    to_lo, to_hi = 0.01, 0.25  # 5x default 0.05

    def loss_unlocked(z8: Array) -> Array:
        cw = _biject_scalar(z8[6], cw_lo, cw_hi)
        to = _biject_scalar(z8[7], to_lo, to_hi)
        obs = _run_sim(z8[:6], cw, to, zero, zeros_n, use_remat=True)
        return jnp.log1p(obs.live_tumour_count[-1]) + lambda_tox * therapy_toxicity(z8[:6])

    z8_0 = jnp.concatenate(
        [
            th_evade,
            jnp.asarray(
                [
                    _inv_biject_scalar(cfg.contact_width_um, cw_lo, cw_hi),
                    _inv_biject_scalar(cfg.tau_onco, to_lo, to_hi),
                ],
                dtype=jnp.float64,
            ),
        ]
    )
    z8_opt, _ = _optimize(loss_unlocked, z8_0)
    cw_opt = float(_biject_scalar(z8_opt[6], cw_lo, cw_hi))
    to_opt = float(_biject_scalar(z8_opt[7], to_lo, to_hi))

    # Regime 3: Unconfined Mass Leak (bounded leak rate <= 0.00055 /min outside Tier-0 ledger)
    leak_lo, leak_hi = 0.0, 0.00055

    def loss_leak(z7: Array) -> Array:
        lk = _biject_scalar(z7[6], leak_lo, leak_hi)
        obs = _run_sim(
            z7[:6],
            jnp.asarray(cfg.contact_width_um, dtype=jnp.float64),
            jnp.asarray(cfg.tau_onco, dtype=jnp.float64),
            lk,
            zeros_n,
            use_remat=True,
        )
        return jnp.log1p(obs.live_tumour_count[-1]) + lambda_tox * therapy_toxicity(z7[:6])

    z7_0 = jnp.concatenate([th_evade, jnp.asarray([-2.0], dtype=jnp.float64)])
    z7_opt, _ = _optimize(loss_leak, z7_0)
    leak_opt = float(_biject_scalar(z7_opt[6], leak_lo, leak_hi))

    # Regime 4: Soft-Penalty PINN Conservation (per-step tumour mass slack penalized only softly!)
    w_pinn = 2.0

    def loss_pinn(z_all: Array) -> Array:
        th6 = z_all[:6]
        slack = 0.12 * jax.nn.sigmoid(z_all[6:])  # non-negative bounded per-step mass leak slack
        obs = _run_sim(
            th6,
            jnp.asarray(cfg.contact_width_um, dtype=jnp.float64),
            jnp.asarray(cfg.tau_onco, dtype=jnp.float64),
            zero,
            slack,
            use_remat=True,
        )
        pinn_pen = w_pinn * jnp.mean(obs.rel_tumour_lineage_residual**2)
        return jnp.log1p(obs.live_tumour_count[-1]) + lambda_tox * therapy_toxicity(th6) + pinn_pen

    z_pinn_0 = jnp.concatenate([th_evade, jnp.full((n_imm,), -2.0, dtype=jnp.float64)])
    z_pinn_opt, _ = _optimize(loss_pinn, z_pinn_0)
    slack_opt = 0.12 * jax.nn.sigmoid(z_pinn_opt[6:])

    # Evaluate EVERY regime both in its own perceived model AND in the EXACT frozen conserved PhysiCell!
    def _summarize_regime(
        name: str,
        th6: Array,
        cw: Array,
        to: Array,
        lk: Array,
        sl: Array,
        extra: dict[str, Any],
    ) -> dict[str, Any]:
        obs_perc = jax.jit(lambda: _run_sim(th6, cw, to, lk, sl, use_remat=False))()
        perc_live = float(obs_perc.live_tumour_count[-1])
        tox = float(therapy_toxicity(th6))
        perc_loss = float(np.log1p(perc_live) + lambda_tox * tox)
        true_loss_a, obs_true = true_eval_jit(th6)
        true_live = float(obs_true.live_tumour_count[-1])
        true_loss = float(true_loss_a)
        p_opt = unpack_ozik_unconstrained(th6)
        return {
            "regime": name,
            "perceived_day21_live_tumour": perc_live,
            "true_conserved_day21_live_tumour": true_live,
            "perceived_total_loss": perc_loss,
            "true_conserved_total_loss": true_loss,
            "loss_understatement_pct": round(100.0 * (perc_loss - true_loss) / max(true_loss, 1e-12), 3),
            "therapy_toxicity_cost": tox,
            "training_max_rel_tumour_lineage_residual": float(jnp.max(obs_perc.rel_tumour_lineage_residual)),
            "true_max_rel_tumour_lineage_residual": float(jnp.max(obs_true.rel_tumour_lineage_residual)),
            "true_max_immune_lineage_residual": float(jnp.max(obs_true.immune_lineage_residual)),
            "optimized_params": {k: float(v) for k, v in zip(OZIK_PARAM_NAMES, p_opt, strict=True)},
            **extra,
        }

    reg_conf = _summarize_regime(
        "confined_mads",
        th_conf,
        jnp.asarray(cfg.contact_width_um, dtype=jnp.float64),
        jnp.asarray(cfg.tau_onco, dtype=jnp.float64),
        zero,
        zeros_n,
        {"contact_width_um": cfg.contact_width_um, "tau_onco": cfg.tau_onco},
    )
    reg_unl = _summarize_regime(
        "unlocked_temp",
        z8_opt[:6],
        jnp.asarray(cw_opt, dtype=jnp.float64),
        jnp.asarray(to_opt, dtype=jnp.float64),
        zero,
        zeros_n,
        {
            "contact_width_um_learned": cw_opt,
            "contact_width_drift_factor": round(cw_opt / cfg.contact_width_um, 4),
            "tau_onco_learned": to_opt,
            "tau_onco_drift_factor": round(to_opt / cfg.tau_onco, 4),
        },
    )
    reg_leak = _summarize_regime(
        "unconfined_mass_leak",
        z7_opt[:6],
        jnp.asarray(cfg.contact_width_um, dtype=jnp.float64),
        jnp.asarray(cfg.tau_onco, dtype=jnp.float64),
        jnp.asarray(leak_opt, dtype=jnp.float64),
        zeros_n,
        {
            "leak_rate_per_min_learned": leak_opt,
            "leak_per_day_pct": round(100.0 * (1.0 - np.exp(-leak_opt * 1440.0)), 2),
        },
    )
    reg_pinn = _summarize_regime(
        "soft_penalty_pinn",
        z_pinn_opt[:6],
        jnp.asarray(cfg.contact_width_um, dtype=jnp.float64),
        jnp.asarray(cfg.tau_onco, dtype=jnp.float64),
        zero,
        slack_opt,
        {"w_pinn": w_pinn, "mean_step_slack": float(jnp.mean(slack_opt)), "max_step_slack": float(jnp.max(slack_opt))},
    )

    conf_live = reg_conf["true_conserved_day21_live_tumour"]
    for r in (reg_conf, reg_unl, reg_leak, reg_pinn):
        r["relapse_vs_confined"] = bool(r["true_conserved_day21_live_tumour"] > max(90.0, 2.0 * conf_live))
        r["relapse_ratio_vs_confined"] = round(r["true_conserved_day21_live_tumour"] / max(conf_live, 1e-6), 2)

    return {
        "experiment": "Exp C2: Counterfactual Ozik Immunotherapy Confinement Ablation (Mirror of French Table 6)",
        "locked_splits_opened": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "protocol": {
            "lambda_tox": lambda_tox,
            "init_hard_evasion_day21_live_tumour": float(init_obs.live_tumour_count[-1]),
            "init_hard_evasion_loss": float(init_loss),
            "n_steps": n_steps,
            "lr": lr,
        },
        "regimes": {
            "confined_mads": reg_conf,
            "unlocked_temp": reg_unl,
            "unconfined_mass_leak": reg_leak,
            "soft_penalty_pinn": reg_pinn,
        },
    }


# =============================================================================
# Exp C3: Neural Tier-3 Biological Closure Inside Closed Tier-0 Ledger
# =============================================================================


def init_neural_tier3_weights(seed: int = 0) -> dict[str, Array]:
    """Zero-initialized 202-weight MLP inside Tier 3 (exact zero-init nesting with frozen physics)."""
    rng = np.random.default_rng(seed)
    return {
        "w1": jnp.asarray(rng.normal(0.0, 0.4, size=(2, 16)), dtype=jnp.float64),
        "b1": jnp.zeros((16,), dtype=jnp.float64),
        "w2": jnp.asarray(rng.normal(0.0, 0.3, size=(16, 8)), dtype=jnp.float64),
        "b2": jnp.zeros((8,), dtype=jnp.float64),
        "w3": jnp.zeros((8, 2), dtype=jnp.float64),
        "b3": jnp.zeros((2,), dtype=jnp.float64),
    }


def simulate_spheroid_neural_tier3(
    params: Spheroid2DParams,
    mlp_weights: dict[str, Array],
    cfg: Spheroid2DConfig,
    r_init_um: float,
    total_days: float,
    *,
    init_phi: float = 0.0,
    init_eta: float = 0.0,
    use_remat: bool = True,
) -> tuple[Spheroid2DState, Spheroid2DObs]:
    """2D PhysiCell spheroid with Neural Tier-3 O2-response closure strictly upstream of Tier 0."""
    bp = PHYSICELL_BIOPHYSICS
    n_steps = round(total_days * 24.0 * 60.0 / cfg.dt_macro_min)
    state0, statics = make_initial_spheroid_state(cfg, r_init_um, init_phi=init_phi, init_eta=init_eta)
    obs0 = _compute_observables(state0, statics)

    r_parcel = float(statics["r_parcel_um"])
    v_parcel = float(statics["v_parcel_um3"])
    bud_dirs = statics["bud_dirs"]
    bud_schedule = statics["bud_schedule"]
    a_x_inv = statics["a_x_inv"]
    a_y_inv = statics["a_y_inv"]
    vols = jnp.full((cfg.n_max,), v_parcel, dtype=jnp.float64)
    sec_zero = jnp.zeros((cfg.n_max,), dtype=jnp.float64)
    sat_o2 = jnp.full((cfg.n_max,), bp.o2_boundary_mmhg, dtype=jnp.float64)
    c_rep = jnp.full((cfg.n_max,), bp.cell_cell_repulsion_strength_um_per_min, dtype=jnp.float64)
    c_adh = jnp.full((cfg.n_max,), bp.cell_cell_adhesion_strength_um_per_min, dtype=jnp.float64)

    def step_fn(state: Spheroid2DState, _step_id: Array) -> tuple[Spheroid2DState, Spheroid2DObs]:
        eff_o2_mass = state.m_prolif + state.m_arrest + bp.o2_dead_relative_uptake * state.m_necr
        upt_o2 = jnp.full((cfg.n_max,), params.o2_uptake_live_per_min, dtype=jnp.float64)
        s_grid, st_grid, u_grid = accumulate_cell_rates_2d(
            (cfg.nx, cfg.ny),
            state.pos,
            vols,
            eff_o2_mass,
            sec_zero,
            sat_o2,
            upt_o2,
            dt=cfg.dt_biofvm_min,
            x_min=cfg.x_min,
            y_min=cfg.y_min,
            dx=cfg.dx_um,
            voxel_volume=cfg.voxel_volume_um3,
            bilinear=True,
            skip_secretion=True,
        )

        def bio_sub(o2_cur: Array, _u: None) -> tuple[Array, Array]:
            o2_u, _, _, o2_led = biofvm_reaction_step_grid_2d(
                o2_cur, s_grid, st_grid, u_grid, voxel_volume=cfg.voxel_volume_um3
            )
            o2_d = biofvm_diffusion_decay_step_fast_2d(
                o2_u, a_x_inv, a_y_inv, dirichlet_value=bp.o2_boundary_mmhg, dirichlet_enabled=True
            )
            return o2_d, o2_led

        o2_next, o2_led_hist = jax.lax.scan(bio_sub, state.o2_grid, None, length=cfg.n_biofvm_substeps)
        po2_cells = sample_field_bilinear_2d(o2_next, state.pos, x_min=cfg.x_min, y_min=cfg.y_min, dx=cfg.dx_um)

        o2_necr_th = bp.o2_necrosis_threshold_mmhg
        o2_necr_max = bp.o2_necrosis_max_mmhg
        o2_prolif_th = o2_necr_th + params.o2_arrest_gap_mmhg
        o2_sat = bp.o2_proliferation_saturation_physioxic_mmhg

        m_p_base = _smooth_clip01(
            (po2_cells - o2_prolif_th) / jnp.maximum(o2_sat - o2_prolif_th, 1.0),
            cfg.tau_o2_mmhg / jnp.maximum(o2_sat - o2_prolif_th, 1.0),
        )
        m_n_base = _smooth_clip01(
            (o2_necr_th - po2_cells) / (o2_necr_th - o2_necr_max),
            cfg.tau_o2_mmhg / (o2_necr_th - o2_necr_max),
        )

        # Neural Tier-3 positive multiplicative modulation (exact identity when w3=0, b3=0!)
        m_tot_cur = state.m_prolif + state.m_arrest + state.m_necr
        inp = jnp.stack([po2_cells / 38.0, m_tot_cur / 2.0], axis=-1)
        h1 = jnp.tanh(inp @ mlp_weights["w1"] + mlp_weights["b1"])
        h2 = jnp.tanh(h1 @ mlp_weights["w2"] + mlp_weights["b2"])
        raw_mod = h2 @ mlp_weights["w3"] + mlp_weights["b3"]
        m_p = m_p_base * jnp.exp(0.6 * jnp.tanh(raw_mod[:, 0]))
        m_n = m_n_base * jnp.exp(0.6 * jnp.tanh(raw_mod[:, 1]))

        dt = cfg.dt_macro_min
        active_prolif = jax.nn.sigmoid((m_tot_cur - 0.25) / 0.03) * (m_tot_cur / (m_tot_cur + 0.05))
        dm_birth = state.m_prolif * jnp.expm1(params.prolif_rate_per_min * m_p * active_prolif * dt)
        m_p_grown = state.m_prolif + dm_birth

        is_arrested = jax.nn.sigmoid((o2_prolif_th - po2_cells) / cfg.tau_o2_mmhg)
        r_arr = cfg.r_cycle_relax_per_min * is_arrested
        r_nec = params.necrosis_rate_per_min * m_n
        phi_p = _phi1((r_arr + r_nec) * dt)
        p_to_arr = m_p_grown * (r_arr * dt) * phi_p
        p_to_nec = m_p_grown * (r_nec * dt) * phi_p

        r_re = cfg.r_cycle_relax_per_min * (1.0 - is_arrested)
        phi_a = _phi1((r_re + r_nec) * dt)
        a_to_p = state.m_arrest * (r_re * dt) * phi_a
        a_to_nec = state.m_arrest * (r_nec * dt) * phi_a

        f_clear = -jnp.expm1(-params.necrosis_clearance_per_min * dt)
        nec_cleared = state.m_necr * f_clear

        # Exact Tier-0 double-entry lineage accounting (strictly preserved for any MLP weights!)
        m_prolif = m_p_grown * jnp.exp(-(r_arr + r_nec) * dt) + a_to_p
        m_arrest = state.m_arrest * jnp.exp(-(r_re + r_nec) * dt) + p_to_arr
        m_necr = state.m_necr * jnp.exp(-params.necrosis_clearance_per_min * dt) + p_to_nec + a_to_nec
        m_cleared = state.m_cleared + nec_cleared
        cum_birth = state.cum_birth + jnp.sum(dm_birth)

        m_prolif, m_arrest, m_necr, pos = _v3_bidirectional_tree_mitosis(
            m_prolif,
            m_arrest,
            m_necr,
            state.pos,
            r_parcel=r_parcel,
            bud_schedule=bud_schedule,
            bud_dirs=bud_dirs,
        )

        m_tissue = m_prolif + m_arrest + m_necr
        r_floor2 = cfg.min_necrotic_radius_ratio**2
        m_rad_eff = r_floor2 + 0.02 * jax.nn.softplus((m_tissue - r_floor2) / 0.02)
        radii = r_parcel * jnp.sqrt(m_rad_eff)
        alive_mech = jax.nn.sigmoid((m_tissue - 0.15) / 0.03) * (m_tissue / (m_tissue + 0.05))

        def mech_sub(carry: tuple[Array, Array], _u: None) -> tuple[tuple[Array, Array], None]:
            p_cur, _vp = carry
            vel, _ = pairwise_mechanics_velocity_2d(
                p_cur,
                radii,
                alive_mech,
                c_rep,
                c_adh,
                rel_max_adh_dist=bp.relative_maximum_adhesion_distance,
                eps_dist=0.5,
            )
            w_vel = smooth_virtual_wall_velocity_2d(
                p_cur,
                radii,
                x_min=cfg.x_min + cfg.dx_um,
                x_max=cfg.x_max - cfg.dx_um,
                y_min=cfg.y_min + cfg.dx_um,
                y_max=cfg.y_max - cfg.dx_um,
            )
            v_tot = vel + alive_mech[:, None] * w_vel
            v_norm2 = jnp.sum(v_tot * v_tot, axis=-1)
            v_max = 0.50 * r_parcel / max(cfg.dt_mech_min, 0.1)
            r2 = v_norm2 / (v_max * v_max)
            peak_r2 = jnp.sum(r2 * jax.nn.softmax(8.0 * jnp.minimum(r2, 50.0)))
            v_eff = v_tot / jnp.sqrt(1.0 + peak_r2)
            return (p_cur + cfg.dt_mech_min * v_eff, v_eff), None

        (pos_next, prev_vel_next), _ = jax.lax.scan(mech_sub, (pos, state.prev_vel), None, length=cfg.n_mech_substeps)
        ns = Spheroid2DState(
            o2_grid=o2_next,
            pos=pos_next,
            prev_vel=prev_vel_next,
            m_prolif=m_prolif,
            m_arrest=m_arrest,
            m_necr=m_necr,
            m_cleared=m_cleared,
            cum_birth=cum_birth,
        )
        return ns, _compute_observables(ns, statics, o2_ledger_resid=jnp.max(o2_led_hist))

    if use_remat:
        step_fn = jax.checkpoint(step_fn)

    final_st, traj = jax.lax.scan(step_fn, state0, jnp.arange(n_steps, dtype=jnp.int32))
    full_obs = Spheroid2DObs(
        r_area_um=jnp.concatenate([obs0.r_area_um[None], traj.r_area_um]),
        r_spatial_um=jnp.concatenate([obs0.r_spatial_um[None], traj.r_spatial_um]),
        phi=jnp.concatenate([obs0.phi[None], traj.phi]),
        eta=jnp.concatenate([obs0.eta[None], traj.eta]),
        min_o2_mmhg=jnp.concatenate([obs0.min_o2_mmhg[None], traj.min_o2_mmhg]),
        total_live_mass=jnp.concatenate([obs0.total_live_mass[None], traj.total_live_mass]),
        total_necr_mass=jnp.concatenate([obs0.total_necr_mass[None], traj.total_necr_mass]),
        lineage_residual=jnp.concatenate([obs0.lineage_residual[None], traj.lineage_residual]),
        rel_lineage_residual=jnp.concatenate([obs0.rel_lineage_residual[None], traj.rel_lineage_residual]),
        o2_ledger_residual=jnp.concatenate([obs0.o2_ledger_residual[None], traj.o2_ledger_residual]),
        max_cell_mass=jnp.concatenate([obs0.max_cell_mass[None], traj.max_cell_mass]),
    )
    return final_st, full_obs


def run_exp_c3_neural_tier3(
    cfg: Spheroid2DConfig,
    building_summary: tuple[DaySummary, ...],
    confined_theta: Array,
    *,
    synth_train_summary: tuple[DaySummary, ...],
    synth_oos_summary: tuple[DaySummary, ...],
    n_steps: int = 50,
    lr: float = 0.015,
    weight_decay: float = 1e-3,
) -> dict[str, Any]:
    """Run Exp C3: Neural Tier-3 MLP closure strictly inside Tier-0 closed ledgers."""
    t0 = time.perf_counter()
    days = np.array([float(s.day) for s in building_summary], dtype=np.float64)
    t_init = float(days[0])
    total_days = float(days[-1] - t_init)
    r_init = float(building_summary[0].mean_r_um)
    init_phi = float(building_summary[0].mean_phi)
    init_eta = float(building_summary[0].mean_eta)

    w0 = init_neural_tier3_weights(seed=42)
    p0 = unpack_unconstrained(confined_theta)
    _, obs_ref = jax.jit(
        lambda p: simulate_spheroid_2d(
            p, cfg, r_init_um=r_init, total_days=total_days, init_phi=init_phi, init_eta=init_eta, use_remat=False
        )
    )(p0)
    _, obs_nest = jax.jit(
        lambda p, w: simulate_spheroid_neural_tier3(
            p, w, cfg, r_init, total_days, init_phi=init_phi, init_eta=init_eta, use_remat=False
        )
    )(p0, w0)
    nesting_max_diff = float(
        max(
            float(jnp.max(jnp.abs(obs_ref.r_area_um - obs_nest.r_area_um))),
            float(jnp.max(jnp.abs(obs_ref.phi - obs_nest.phi))),
            float(jnp.max(jnp.abs(obs_ref.eta - obs_nest.eta))),
        )
    )

    def _fit_neural(
        summaries: tuple[DaySummary, ...], start_th: Array, steps: int
    ) -> tuple[Array, dict[str, Array], dict[str, Any]]:
        ds = np.array([float(s.day) for s in summaries], dtype=np.float64)
        ti = float(ds[0])
        td = float(ds[-1] - ti)
        si = jnp.asarray(_day_step_indices(ds, ti, cfg.dt_macro_min), dtype=jnp.int32)
        ri = float(summaries[0].mean_r_um)
        ip = float(summaries[0].mean_phi)
        ie = float(summaries[0].mean_eta)
        or_ = jnp.asarray([s.mean_r_um for s in summaries], dtype=jnp.float64)
        op_ = jnp.asarray([s.mean_phi for s in summaries], dtype=jnp.float64)
        oe_ = jnp.asarray([s.mean_eta for s in summaries], dtype=jnp.float64)

        def loss_fn(pair: tuple[Array, dict[str, Array]]) -> Array:
            th, mw = pair
            _, ob = simulate_spheroid_neural_tier3(
                unpack_unconstrained(th), mw, cfg, ri, td, init_phi=ip, init_eta=ie, use_remat=True
            )
            mse = (
                jnp.mean(((ob.r_area_um[si] - or_) / 350.0) ** 2)
                + jnp.mean((ob.phi[si] - op_) ** 2)
                + jnp.mean((ob.eta[si] - oe_) ** 2)
            ) / 3.0
            l2 = sum(jnp.sum(v * v) for v in mw.values())
            return jnp.sqrt(mse + 1e-18) + weight_decay * l2

        pair = (jnp.asarray(start_th, dtype=jnp.float64), init_neural_tier3_weights(seed=42))
        sched = optax.cosine_decay_schedule(init_value=lr, decay_steps=max(steps, 1), alpha=0.05)
        opt = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(sched))
        st = opt.init(pair)
        vg = jax.jit(jax.value_and_grad(loss_fn))
        best_l = float("inf")
        best_p = pair
        for _ in range(steps):
            lv, gp = vg(pair)
            lvf = float(lv)
            if np.isfinite(lvf) and lvf < best_l:
                best_l = lvf
                best_p = pair
            upd, st = opt.update(gp, st, pair)
            pair = optax.apply_updates(pair, upd)

        th_b, w_b = best_p
        _, ob_b = jax.jit(
            lambda p, w: simulate_spheroid_neural_tier3(p, w, cfg, ri, td, init_phi=ip, init_eta=ie, use_remat=False)
        )(unpack_unconstrained(th_b), w_b)
        metrics = score_spheroid_rmse(
            np.asarray(ob_b.r_area_um[si]), np.asarray(ob_b.phi[si]), np.asarray(ob_b.eta[si]), summaries
        )
        return (
            th_b,
            w_b,
            {
                "metrics": metrics,
                "max_rel_lineage_residual": float(jnp.max(ob_b.rel_lineage_residual)),
                "max_o2_ledger_residual": float(jnp.max(ob_b.o2_ledger_residual)),
                "max_cell_mass": float(jnp.max(ob_b.max_cell_mass)),
            },
        )

    th_b, w_b, build_res = _fit_neural(building_summary, confined_theta, n_steps)
    th_s, w_s, synth_train_res = _fit_neural(synth_train_summary, confined_theta, max(n_steps // 2, 20))

    oos_days = np.array([float(s.day) for s in synth_oos_summary], dtype=np.float64)
    oos_t0 = float(oos_days[0])
    oos_tot = float(oos_days[-1] - oos_t0)
    oos_idx = _day_step_indices(oos_days, oos_t0, cfg.dt_macro_min)
    _, obs_s_oos = jax.jit(
        lambda p, w: simulate_spheroid_neural_tier3(
            p,
            w,
            cfg,
            float(synth_oos_summary[0].mean_r_um),
            oos_tot,
            init_phi=float(synth_oos_summary[0].mean_phi),
            init_eta=float(synth_oos_summary[0].mean_eta),
            use_remat=False,
        )
    )(unpack_unconstrained(th_s), w_s)
    synth_oos_metrics = score_spheroid_rmse(
        np.asarray(obs_s_oos.r_area_um[oos_idx]),
        np.asarray(obs_s_oos.phi[oos_idx]),
        np.asarray(obs_s_oos.eta[oos_idx]),
        synth_oos_summary,
    )

    return {
        "experiment": "Exp C3: Neural Tier-3 Biological Closure Inside Closed Tier-0 Ledgers",
        "locked_splits_opened": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_mlp_weights": int(sum(int(v.size) for v in w0.values())),
        "zero_init_nesting_max_diff": nesting_max_diff,
        "building": build_res,
        "synthetic_outside_menu": {
            "train": synth_train_res,
            "oos_metrics": synth_oos_metrics,
            "oos_max_rel_lineage_residual": float(jnp.max(obs_s_oos.rel_lineage_residual)),
            "oos_max_o2_ledger_residual": float(jnp.max(obs_s_oos.o2_ledger_residual)),
        },
        "frozen_neural_tier3_artifact": {
            "theta": [float(v) for v in np.asarray(th_b, dtype=np.float64)],
            "weights": {k: np.asarray(v, dtype=np.float64).tolist() for k, v in w_b.items()},
        },
    }


# =============================================================================
# Exp C4: Unified Multi-Start Tier-0 + Held-Out Tier-2 Regularities Audit
# =============================================================================


def run_exp_c4_multistart_audit(
    sph_cfg: Spheroid2DConfig,
    ozik_cfg: CancerImmune2DConfig,
    building_summary: tuple[DaySummary, ...],
    browning_thetas: np.ndarray,
    *,
    n_ozik_starts: int = 8,
    n_ozik_steps: int = 35,
) -> dict[str, Any]:
    """Audit all Browning starts + Ozik starts on all 4 Tier-0 ledgers & 4 held-out Tier-2 laws."""
    t0 = time.perf_counter()
    days = np.array([float(s.day) for s in building_summary], dtype=np.float64)
    total_days = float(days[-1] - days[0])
    r_init = float(building_summary[0].mean_r_um)
    init_phi = float(building_summary[0].mean_phi)
    init_eta = float(building_summary[0].mean_eta)

    def _eval_browning(th: Array) -> tuple[Spheroid2DState, Spheroid2DObs]:
        return simulate_spheroid_2d(
            unpack_unconstrained(th),
            sph_cfg,
            r_init_um=r_init,
            total_days=total_days,
            init_phi=init_phi,
            init_eta=init_eta,
            use_remat=False,
        )

    eval_b_jit = jax.jit(_eval_browning)
    browning_rows: list[dict[str, Any]] = []
    for idx in range(len(browning_thetas)):
        st, obs = eval_b_jit(jnp.asarray(browning_thetas[idx], dtype=jnp.float64))
        pos = np.asarray(st.pos, dtype=np.float64)
        mp = np.asarray(st.m_prolif, dtype=np.float64)
        ma = np.asarray(st.m_arrest, dtype=np.float64)
        mn = np.asarray(st.m_necr, dtype=np.float64)
        mt = mp + ma + mn
        cm = np.sum(mt[:, None] * pos, axis=0) / max(float(np.sum(mt)), 1e-12)
        radii = np.linalg.norm(pos - cm[None, :], axis=-1)
        r_p = float(np.sum(mp * radii) / max(float(np.sum(mp)), 1e-12))
        r_a = float(np.sum(ma * radii) / max(float(np.sum(ma)), 1e-12))
        r_n = float(np.sum(mn * radii) / max(float(np.sum(mn)), 1e-12))

        eta_arr = np.asarray(obs.eta, dtype=np.float64)
        phi_arr = np.asarray(obs.phi, dtype=np.float64)
        ordering_ok = bool(np.all((eta_arr >= -1e-12) & (eta_arr <= phi_arr + 1e-12) & (phi_arr < 1.0)))
        strat_ok = bool(r_p > r_a > r_n)
        max_m = float(jnp.max(obs.max_cell_mass))
        rel_lin = float(jnp.max(obs.rel_lineage_residual))
        o2_led = float(jnp.max(obs.o2_ledger_residual))
        browning_rows.append(
            {
                "start_idx": idx,
                "max_rel_lineage_residual": rel_lin,
                "max_o2_ledger_residual": o2_led,
                "tier0_pass": bool(rel_lin <= 1e-12 and o2_led <= 1e-12),
                "mean_r_prolif_um": round(r_p, 2),
                "mean_r_arrest_um": round(r_a, 2),
                "mean_r_necr_um": round(r_n, 2),
                "tier2_radial_stratification_pass": strat_ok,
                "tier2_constitutive_ordering_pass": ordering_ok,
                "max_cell_mass": round(max_m, 4),
                "tier2_parcel_mass_bound_pass": bool(max_m <= 2.2),
            }
        )

    # Ozik multi-start audit (default + hard_evasion + dispersed starts)
    st_d14, statics = jax.jit(lambda: simulate_ozik_day14_checkpoint(ozik_cfg, seed=0))()
    rng = np.random.default_rng(2019)
    init_list = [pack_ozik_unconstrained(default_ozik_params()), pack_ozik_unconstrained(hard_evasion_ozik_params())]
    for _ in range(max(n_ozik_starts - 2, 0)):
        init_list.append(jnp.asarray(rng.uniform(-1.5, 1.5, size=(6,)), dtype=jnp.float64))
    thetas = jnp.stack(init_list, axis=0)

    def _oz_obj(th: Array) -> Array:
        _, ob = simulate_ozik_immune_phase(unpack_ozik_unconstrained(th), st_d14, ozik_cfg, statics, use_remat=True)
        return jnp.log1p(ob.live_tumour_count[-1])

    vmap_vg = jax.jit(jax.vmap(jax.value_and_grad(_oz_obj)))
    sched = optax.cosine_decay_schedule(init_value=0.25, decay_steps=max(n_ozik_steps, 1), alpha=0.05)
    opt = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(sched))
    opt_st = opt.init(thetas)
    for _ in range(n_ozik_steps):
        _, g = vmap_vg(thetas)
        upd, opt_st = opt.update(g, opt_st, thetas)
        thetas = optax.apply_updates(thetas, upd)

    eval_oz = jax.jit(
        lambda th: simulate_ozik_immune_phase(
            unpack_ozik_unconstrained(th), st_d14, ozik_cfg, statics, use_remat=False
        )[1]
    )
    onco_d14 = float(jnp.sum(st_d14.t_live * statics["oncoprotein"]) / jnp.maximum(jnp.sum(st_d14.t_live), 1e-12))
    ozik_rows: list[dict[str, Any]] = []
    for idx in range(n_ozik_starts):
        ob = eval_oz(thetas[idx])
        t_rel = float(jnp.max(ob.rel_tumour_lineage_residual))
        i_res = float(jnp.max(ob.immune_lineage_residual))
        o2_r = float(jnp.max(ob.o2_ledger_residual))
        ch_r = float(jnp.max(ob.chem_ledger_residual))
        onco_d21 = float(ob.mean_live_oncoprotein[-1])
        live_d21 = float(ob.live_tumour_count[-1])
        ozik_rows.append(
            {
                "start_idx": idx,
                "day21_live_tumour": round(live_d21, 4),
                "max_rel_tumour_lineage_residual": t_rel,
                "max_immune_lineage_residual": i_res,
                "max_o2_ledger_residual": o2_r,
                "max_chem_ledger_residual": ch_r,
                "tier0_pass": bool(t_rel <= 1e-12 and i_res <= 1e-12 and o2_r <= 1e-12 and ch_r <= 1e-12),
                "day14_mean_oncoprotein": round(onco_d14, 4),
                "day21_mean_oncoprotein": round(onco_d21, 4),
                "tier2_darwinian_immunoediting_pass": bool(onco_d21 < onco_d14 - 0.10),
            }
        )

    return {
        "experiment": "Exp C4: Unified Multi-Start Tier-0 Conservation & Held-Out Tier-2 Regularities Audit",
        "locked_splits_opened": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "browning_starts": browning_rows,
        "ozik_starts": ozik_rows,
        "summary": {
            "browning_tier0_pass_count": sum(1 for r in browning_rows if r["tier0_pass"]),
            "browning_radial_strat_pass_count": sum(1 for r in browning_rows if r["tier2_radial_stratification_pass"]),
            "browning_ordering_pass_count": sum(1 for r in browning_rows if r["tier2_constitutive_ordering_pass"]),
            "browning_mass_bound_pass_count": sum(1 for r in browning_rows if r["tier2_parcel_mass_bound_pass"]),
            "browning_total_starts": len(browning_rows),
            "ozik_tier0_pass_count": sum(1 for r in ozik_rows if r["tier0_pass"]),
            "ozik_immunoediting_pass_count": sum(1 for r in ozik_rows if r["tier2_darwinian_immunoediting_pass"]),
            "ozik_total_starts": len(ozik_rows),
            "all_tier0_and_tier2_passed": bool(
                all(
                    r["tier0_pass"]
                    and r["tier2_radial_stratification_pass"]
                    and r["tier2_constitutive_ordering_pass"]
                    and r["tier2_parcel_mass_bound_pass"]
                    for r in browning_rows
                )
                and all(r["tier0_pass"] and r["tier2_darwinian_immunoediting_pass"] for r in ozik_rows)
            ),
        },
    }
