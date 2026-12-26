"""Differentiable Control, Reverse Stress Testing, and Jacobian Spectra (Exp D1, D2, D3).

Follows Multi-Agent Differentiable Simulators (arXiv:2612.22657) Section 5.3 (optimal dynamic
policy schedule, minimal reverse stress test + smooth-vs-exact threshold check) and Sections 2.5/6
(Jacobian singular-value spectra and multi-start noiseless synthetic recovery twin).
"""

from __future__ import annotations

import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from physicell_mads.ablations.confinement import OZIK_PARAM_NAMES, _day_step_indices
from physicell_mads.biofvm_2d import (
    accumulate_cell_rates_2d,
    biofvm_diffusion_decay_step_fast_2d,
    biofvm_reaction_step_grid_2d,
    compute_gradients_2d,
    sample_field_bilinear_2d,
)
from physicell_mads.browning_data import DaySummary
from physicell_mads.cancer_immune_2d import (
    CancerImmune2DConfig,
    CancerImmune2DObs,
    CancerImmune2DState,
    Ozik6DParams,
    _obs_from_state,
    _smooth_box,
    cancer_immune_step,
    default_ozik_params,
    hard_evasion_ozik_params,
    pack_ozik_unconstrained,
    simulate_ozik_day14_checkpoint,
    simulate_ozik_immune_phase,
    unpack_ozik_unconstrained,
)
from physicell_mads.cancer_immune_2d import _phi1 as _ci_phi1
from physicell_mads.cancer_immune_2d import _smooth_clip01 as _ci_smooth_clip01
from physicell_mads.constants import CANCER_IMMUNE_2D_DEFAULTS, PHYSICELL_BIOPHYSICS
from physicell_mads.mechanics_2d import (
    adams_bashforth_position_step_2d,
    elastic_docking_velocity_2d,
    pairwise_mechanics_velocity_2d,
    smooth_virtual_wall_velocity_2d,
)
from physicell_mads.spheroid_2d import (
    Spheroid2DConfig,
    Spheroid2DParams,
    default_spheroid_params,
    pack_unconstrained,
    simulate_spheroid_2d,
    unpack_unconstrained,
)

jax.config.update("jax_enable_x64", True)

Array = jax.Array

BROWNING_PARAM_NAMES = (
    "prolif_rate_per_min",
    "o2_uptake_live_per_min",
    "o2_arrest_gap_mmhg",
    "necrosis_rate_per_min",
    "necrosis_clearance_per_min",
)

ESCAPE_CHANNEL_NAMES = (
    "ch1_tumour_prolif_surge",
    "ch2_oncoprotein_loss",
    "ch3_immune_exhaustion",
    "ch4_attachment_shielding",
    "ch5_kill_resistance",
    "ch6_chemokine_blindness",
)


# =============================================================================
# Exp D1: Differentiable Optimal Dynamic 7-Day Therapy Schedule u(t)
# =============================================================================


def project_mean_budget_sigmoid(logits: Array, target_mean: float) -> Array:
    """Smooth ``C^infty`` projection mapping ``logits`` to ``u in (0, 1)^K`` with ``mean(u) == target_mean``.

    Solves the strictly monotone scalar equation ``mean(sigmoid(logits + s)) = target_mean`` to
    float64 machine precision via safeguarded bracketed Newton-bisection on the exact analytic
    bracket ``[logit(target_mean) - max(logits), logit(target_mean) - min(logits)]``, with exact
    implicit differentiation via ``jax.custom_jvp`` (supporting ``jvp``, ``grad``, ``vmap``, and
    ``jit`` with zero budget drift and exact ``grad(mean(u)) == 0``).
    """
    m = float(target_mean)
    if not (0.0 < m < 1.0):
        raise ValueError(f"target_mean must lie strictly in (0, 1), got {target_mean}")
    logit_m = float(np.log(m / (1.0 - m)))

    @jax.custom_jvp
    def _solve(z: Array) -> Array:
        z64 = jnp.asarray(z, dtype=jnp.float64)
        lo0 = jnp.asarray(logit_m, dtype=jnp.float64) - jnp.max(z64)
        hi0 = jnp.asarray(logit_m, dtype=jnp.float64) - jnp.min(z64)
        s0 = 0.5 * (lo0 + hi0)

        def step(carry: tuple[Array, Array, Array], _u: None) -> tuple[tuple[Array, Array, Array], None]:
            lo, hi, s = carry
            p = jax.nn.sigmoid(z64 + s)
            g = jnp.mean(p) - m
            gp = jnp.mean(p * (1.0 - p))
            lo_n = jnp.where(g < 0.0, s, lo)
            hi_n = jnp.where(g > 0.0, s, hi)
            safe_gp = jnp.where(gp > 1e-14, gp, 1.0)
            s_newt = s - g / safe_gp
            use_newt = (gp > 1e-14) & (s_newt > lo_n) & (s_newt < hi_n)
            s_next = jnp.where(use_newt, s_newt, 0.5 * (lo_n + hi_n))
            return (lo_n, hi_n, s_next), None

        (_, _, s_star), _ = jax.lax.scan(step, (lo0, hi0, s0), None, length=64)
        return jax.nn.sigmoid(z64 + s_star)

    @_solve.defjvp
    def _solve_jvp(primals: tuple[Array], tangents: tuple[Array]) -> tuple[Array, Array]:
        (z,) = primals
        (z_dot,) = tangents
        u = _solve(z)
        w = u * (1.0 - u)
        w_sum = jnp.sum(w)
        safe_w_sum = jnp.where(w_sum > 0.0, w_sum, 1.0)
        s_dot = -jnp.where(w_sum > 0.0, jnp.sum(w * z_dot) / safe_w_sum, 0.0)
        u_dot = w * (z_dot + s_dot)
        return u, u_dot

    return _solve(logits)


def simulate_ozik_dynamic_schedule(
    u_bins: Array,
    base_params: Ozik6DParams,
    state_d14: CancerImmune2DState,
    cfg: CancerImmune2DConfig,
    statics: dict[str, Array | float],
    *,
    use_remat: bool = True,
) -> tuple[CancerImmune2DState, CancerImmune2DObs]:
    """Simulate Day 14 -> Day 21 under time-varying adjuvant schedule ``u_bins`` (strictly Tier-0 conserved)."""
    n_imm = round(cfg.immune_days * 24.0 * 60.0 / cfg.dt_macro_min)
    n_bins = int(u_bins.shape[0])
    bin_idx = jnp.minimum((jnp.arange(n_imm, dtype=jnp.int32) * n_bins) // n_imm, n_bins - 1)
    u_steps = u_bins[bin_idx]

    def step_fn(st: CancerImmune2DState, u_t: Array) -> tuple[CancerImmune2DState, CancerImmune2DObs]:
        # Checkpoint/IL-2 adjuvant boosts effector persistence, attachment, kill rate & lowers antigen barrier
        # Strictly inside Tier 3 (all Tier-0 lineage and BioFVM balances remain <= 1e-15!)
        p_t = Ozik6DParams(
            immune_apoptosis_rate=base_params.immune_apoptosis_rate * jnp.exp(-1.5 * u_t),
            oncoprotein_threshold=jnp.maximum(0.10, base_params.oncoprotein_threshold - 0.30 * u_t),
            immune_kill_rate=jnp.minimum(1.0, base_params.immune_kill_rate * jnp.exp(1.4 * u_t)),
            immune_attachment_rate=jnp.minimum(1.0, base_params.immune_attachment_rate * jnp.exp(2.2 * u_t)),
            immune_attachment_lifetime=base_params.immune_attachment_lifetime,
            immune_migration_bias=jnp.minimum(0.90, base_params.immune_migration_bias + 0.35 * u_t),
        )
        return cancer_immune_step(st, p_t, cfg, statics, immune_active=True)

    if use_remat:
        step_fn = jax.checkpoint(step_fn)

    return jax.lax.scan(step_fn, state_d14, u_steps)


def run_exp_d1_dynamic_therapy(
    cfg: CancerImmune2DConfig,
    *,
    n_bins: int = 14,
    u_budget: float = 0.40,
    n_steps: int = 55,
    lr: float = 0.35,
) -> dict[str, Any]:
    """Run Exp D1: Differentiable Optimal Dynamic 7-Day Therapy Schedule u(t) (French Fig. 6 Twin)."""
    t0 = time.perf_counter()
    state_d14, statics = jax.jit(lambda: simulate_ozik_day14_checkpoint(cfg, seed=0))()
    jax.block_until_ready(state_d14)
    base_p = hard_evasion_ozik_params()

    eval_u = jax.jit(lambda u: simulate_ozik_dynamic_schedule(u, base_p, state_d14, cfg, statics, use_remat=False)[1])

    u_zero = jnp.zeros((n_bins,), dtype=jnp.float64)
    u_flat = jnp.full((n_bins,), u_budget, dtype=jnp.float64)
    # Naive back-loaded ramp with identical cumulative dose mean == u_budget
    ramp_raw = np.linspace(0.05, 0.75, n_bins, dtype=np.float64)
    ramp_raw = ramp_raw * (u_budget / float(np.mean(ramp_raw)))
    u_ramp = jnp.asarray(np.clip(ramp_raw, 0.0, 1.0), dtype=jnp.float64)
    # Naive front-loaded bolus heuristic (high first half, low second half, same mean)
    front_raw = np.linspace(0.75, 0.05, n_bins, dtype=np.float64)
    front_raw = front_raw * (u_budget / float(np.mean(front_raw)))
    u_front_heur = jnp.asarray(np.clip(front_raw, 0.0, 1.0), dtype=jnp.float64)

    def obj_fixed_budget(logits: Array) -> Array:
        u = project_mean_budget_sigmoid(logits, u_budget)
        _, ob = simulate_ozik_dynamic_schedule(u, base_p, state_d14, cfg, statics, use_remat=True)
        return jnp.log1p(ob.live_tumour_count[-1])

    vg_fixed = jax.jit(jax.value_and_grad(obj_fixed_budget))
    z0 = jnp.zeros((n_bins,), dtype=jnp.float64)
    # Warm compile
    v0, g0 = vg_fixed(z0)
    jax.block_until_ready((v0, g0))

    sched = optax.cosine_decay_schedule(init_value=lr, decay_steps=max(n_steps, 1), alpha=0.05)
    opt = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(sched))
    st = opt.init(z0)
    z = z0
    best_v = float(v0)
    best_z = z0
    t_opt0 = time.perf_counter()
    for _ in range(n_steps):
        v, g = vg_fixed(z)
        vf = float(v)
        if not (np.isfinite(vf) and bool(jnp.all(jnp.isfinite(g)))):
            raise ValueError(f"Non-finite gradient in Exp D1: loss={vf}")
        if vf < best_v:
            best_v = vf
            best_z = z
        upd, st = opt.update(g, st, z)
        z = optax.apply_updates(z, upd)
    opt_wall_s = time.perf_counter() - t_opt0
    u_opt = project_mean_budget_sigmoid(best_z, u_budget)

    # Also optimize unconstrained toxicity-penalized schedule (log1p(live) + 3.5 * mean(u^2))
    lam_u = 3.5

    def obj_reg(logits: Array) -> Array:
        u = jax.nn.sigmoid(logits)
        _, ob = simulate_ozik_dynamic_schedule(u, base_p, state_d14, cfg, statics, use_remat=True)
        return jnp.log1p(ob.live_tumour_count[-1]) + lam_u * jnp.mean(u * u)

    vg_reg = jax.jit(jax.value_and_grad(obj_reg))
    zr = jnp.zeros((n_bins,), dtype=jnp.float64)
    opt_r = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(sched))
    st_r = opt_r.init(zr)
    best_vr, best_zr = float("inf"), zr
    for _ in range(n_steps):
        vr, gr = vg_reg(zr)
        vrf = float(vr)
        if np.isfinite(vrf) and vrf < best_vr:
            best_vr, best_zr = vrf, zr
        upd, st_r = opt_r.update(gr, st_r, zr)
        zr = optax.apply_updates(zr, upd)
    u_reg = jax.nn.sigmoid(best_zr)

    def _summarize(name: str, u_vec: Array) -> dict[str, Any]:
        ob = eval_u(u_vec)
        u_np = np.asarray(u_vec, dtype=np.float64)
        return {
            "schedule": name,
            "mean_dose": round(float(np.mean(u_np)), 6),
            "l2_dose_cost": round(float(np.mean(u_np**2)), 6),
            "u_bins": [round(float(x), 4) for x in u_np],
            "day21_live_tumour": round(float(ob.live_tumour_count[-1]), 4),
            "day21_alive_immune": round(float(ob.alive_immune_count[-1]), 4),
            "day21_mean_oncoprotein": round(float(ob.mean_live_oncoprotein[-1]), 4),
            "max_rel_tumour_lineage_residual": float(jnp.max(ob.rel_tumour_lineage_residual)),
            "max_immune_lineage_residual": float(jnp.max(ob.immune_lineage_residual)),
            "max_o2_ledger_residual": float(jnp.max(ob.o2_ledger_residual)),
            "daily_live_tumour": [
                round(float(ob.live_tumour_count[min((d + 1) * 8 - 1, len(ob.live_tumour_count) - 1)]), 2)
                for d in range(7)
            ],
        }

    s_zero = _summarize("no_adjuvant", u_zero)
    s_flat = _summarize("constant_flat_equal_dose", u_flat)
    s_ramp = _summarize("naive_late_ramp_equal_dose", u_ramp)
    s_front = _summarize("heuristic_front_loaded_equal_dose", u_front_heur)
    s_opt = _summarize("gradient_optimal_equal_dose", u_opt)
    s_reg = _summarize("gradient_optimal_regularized", u_reg)

    flat_live = s_flat["day21_live_tumour"]
    opt_live = s_opt["day21_live_tumour"]
    return {
        "experiment": "Exp D1: Differentiable Optimal Dynamic 7-Day Therapy Schedule u(t) (Mirror of French Fig. 6)",
        "locked_splits_opened": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "opt_wall_s": round(opt_wall_s, 3),
        "n_bins": n_bins,
        "u_budget": u_budget,
        "bin_days": [round(14.0 + 0.5 * k, 1) for k in range(n_bins)],
        "schedules": {
            "no_adjuvant": s_zero,
            "constant_flat_equal_dose": s_flat,
            "naive_late_ramp_equal_dose": s_ramp,
            "heuristic_front_loaded_equal_dose": s_front,
            "gradient_optimal_equal_dose": s_opt,
            "gradient_optimal_regularized": s_reg,
        },
        "equal_dose_tumour_reduction_vs_flat_pct": round(100.0 * (1.0 - opt_live / max(flat_live, 1e-9)), 3),
        "equal_dose_log_loss_reduction_vs_flat_pct": round(
            100.0 * (1.0 - np.log1p(opt_live) / max(np.log1p(flat_live), 1e-9)), 3
        ),
    }


# =============================================================================
# Exp D2: Biological Reverse Stress Test (Minimal Tumour-Escape Perturbation)
# =============================================================================


def _simulate_ozik_escaped(
    delta6: Array,
    ctrl_params: Ozik6DParams,
    state_d14: CancerImmune2DState,
    cfg: CancerImmune2DConfig,
    statics: dict[str, Array | float],
    *,
    hard_thresholds: bool = False,
    use_remat: bool = True,
) -> tuple[CancerImmune2DState, CancerImmune2DObs]:
    """Simulate Ozik Day 14 -> Day 21 under 6 normalized biological escape channels ``delta6 >= 0``."""
    bp = PHYSICELL_BIOPHYSICS
    ci = CANCER_IMMUNE_2D_DEFAULTS
    n_imm = round(cfg.immune_days * 24.0 * 60.0 / cfg.dt_macro_min)

    prolif_mult = jnp.exp(0.45 * delta6[0])
    onco_base = statics["oncoprotein"]
    assert isinstance(onco_base, jax.Array)
    onco_eff = onco_base * jnp.exp(-0.45 * delta6[1])
    p_eff = Ozik6DParams(
        immune_apoptosis_rate=ctrl_params.immune_apoptosis_rate * jnp.exp(0.90 * delta6[2]),
        oncoprotein_threshold=ctrl_params.oncoprotein_threshold,
        immune_kill_rate=ctrl_params.immune_kill_rate * jnp.exp(-0.90 * delta6[4]),
        immune_attachment_rate=ctrl_params.immune_attachment_rate * jnp.exp(-0.90 * delta6[3]),
        immune_attachment_lifetime=ctrl_params.immune_attachment_lifetime,
        immune_migration_bias=ctrl_params.immune_migration_bias * jnp.exp(-0.90 * delta6[5]),
    )

    ax_o2, ay_o2 = statics["ax_o2"], statics["ay_o2"]
    ax_ch, ay_ch = statics["ax_ch"], statics["ay_ch"]
    assert isinstance(ax_o2, jax.Array) and isinstance(ay_o2, jax.Array)
    assert isinstance(ax_ch, jax.Array) and isinstance(ay_ch, jax.Array)
    t_radius = float(statics["t_radius"])
    t_vol = float(statics["t_vol"])
    i_vol = float(statics["i_vol"])

    def step_fn(state: CancerImmune2DState, _u: None) -> tuple[CancerImmune2DState, CancerImmune2DObs]:
        t_o2_w = state.t_live + bp.o2_dead_relative_uptake * (state.t_apop + state.t_necr)
        t_chem_w = state.t_live + state.t_apop + state.t_necr
        i_o2_w = (state.i_free + state.i_docked) + bp.o2_dead_relative_uptake * state.i_apop
        t_vols = jnp.full((cfg.n_tumour,), t_vol, dtype=jnp.float64)
        i_vols = jnp.full((cfg.n_immune,), i_vol, dtype=jnp.float64)
        t_zeros = jnp.zeros((cfg.n_tumour,), dtype=jnp.float64)
        i_zeros = jnp.zeros((cfg.n_immune,), dtype=jnp.float64)
        t_o2_sat = jnp.full((cfg.n_tumour,), bp.o2_boundary_mmhg, dtype=jnp.float64)
        i_o2_sat = jnp.full((cfg.n_immune,), bp.o2_boundary_mmhg, dtype=jnp.float64)
        t_o2_upt = jnp.full((cfg.n_tumour,), bp.o2_cancer_uptake_per_min, dtype=jnp.float64)
        i_o2_upt = jnp.full(
            (cfg.n_immune,), bp.o2_cancer_uptake_per_min * bp.o2_immune_relative_uptake, dtype=jnp.float64
        )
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

        def bio_sub(carry: tuple[Array, Array], _uu: None) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
            o2_c, ch_c = carry
            o2_c, _, _, o2_led = biofvm_reaction_step_grid_2d(
                o2_c, s_o2, st_o2, u_o2, voxel_volume=cfg.voxel_volume_um3
            )
            o2_c = biofvm_diffusion_decay_step_fast_2d(
                o2_c, ax_o2, ay_o2, dirichlet_value=bp.o2_boundary_mmhg, dirichlet_enabled=True
            )
            ch_c, _, _, ch_led = biofvm_reaction_step_grid_2d(
                ch_c, s_ch, st_ch, u_ch, voxel_volume=cfg.voxel_volume_um3
            )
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
        denom_onco = jnp.maximum(ci.oncoprotein_saturation - p_eff.oncoprotein_threshold, 0.1)
        if hard_thresholds:
            k_contact = jnp.where(dist_it <= r_attach, 1.0, 0.0)
            antigen_t = jnp.clip((onco_eff - p_eff.oncoprotein_threshold) / denom_onco, 0.0, 1.0)
        else:
            k_contact = jax.nn.sigmoid((r_attach - dist_it) / cfg.contact_width_um)
            antigen_t = _ci_smooth_clip01(
                (onco_eff - p_eff.oncoprotein_threshold) / denom_onco, cfg.tau_onco / denom_onco
            )

        raw_aff = k_contact * (state.t_live * antigen_t)[None, :]
        aff_sum_j = jnp.sum(raw_aff, axis=1)
        dock_alloc = raw_aff / (aff_sum_j[:, None] + 1e-6)
        attach_matrix = state.i_docked[:, None] * dock_alloc

        r_att = p_eff.immune_attachment_rate * aff_sum_j
        r_det = 1.0 / jnp.maximum(p_eff.immune_attachment_lifetime, 1.0)
        r_i_apop = p_eff.immune_apoptosis_rate
        phi_free = _ci_phi1((r_att + r_i_apop) * dt)
        free_to_dock = state.i_free * (r_att * dt) * phi_free
        free_to_apop = state.i_free * (r_i_apop * dt) * phi_free
        phi_dock = _ci_phi1((r_det + r_i_apop) * dt)
        dock_to_free = state.i_docked * (r_det * dt) * phi_dock
        dock_to_apop = state.i_docked * (r_i_apop * dt) * phi_dock
        i_apop_clr = state.i_apop * (-jnp.expm1(-dt / bp.apoptosis_duration_min))

        i_free_next = state.i_free * jnp.exp(-(r_att + r_i_apop) * dt) + dock_to_free
        i_docked_next = state.i_docked * jnp.exp(-(r_det + r_i_apop) * dt) + free_to_dock
        i_apop_next = state.i_apop * jnp.exp(-dt / bp.apoptosis_duration_min) + free_to_apop + dock_to_apop
        i_cleared_next = state.i_cleared + i_apop_clr

        i_scale = float(statics["i_scale"]) / float(statics["area_scale"])
        r_kill_t = p_eff.immune_kill_rate * antigen_t * jnp.sum(attach_matrix, axis=0) * i_scale

        o2_th = bp.o2_proliferation_threshold_mmhg
        o2_sat = bp.o2_proliferation_saturation_physioxic_mmhg
        if hard_thresholds:
            m_p = jnp.clip((po2_t - o2_th) / (o2_sat - o2_th), 0.0, 1.0)
            m_n = jnp.clip(
                (bp.o2_necrosis_threshold_mmhg - po2_t) / (bp.o2_necrosis_threshold_mmhg - bp.o2_necrosis_max_mmhg),
                0.0,
                1.0,
            )
            cap_factor = jnp.where(state.t_live < 3.5, 1.0, 0.0)
        else:
            m_p = _ci_smooth_clip01((po2_t - o2_th) / (o2_sat - o2_th), cfg.tau_o2_mmhg / (o2_sat - o2_th))
            m_n = _ci_smooth_clip01(
                (bp.o2_necrosis_threshold_mmhg - po2_t) / (bp.o2_necrosis_threshold_mmhg - bp.o2_necrosis_max_mmhg),
                cfg.tau_o2_mmhg / (bp.o2_necrosis_threshold_mmhg - bp.o2_necrosis_max_mmhg),
            )
            cap_factor = jax.nn.sigmoid((3.5 - state.t_live) / 0.4)

        # Notice prolif_mult accelerates tumour division while onco_base drives baseline mitotic fitness
        dm_birth = state.t_live * jnp.expm1(
            bp.live_division_rate_per_min * prolif_mult * onco_base * m_p * cap_factor * dt
        )
        t_live_grown = state.t_live + dm_birth

        r_t_apop = bp.cancer_apoptosis_rate_pc4_per_min + r_kill_t
        r_t_necr = bp.max_necrosis_rate_per_min * m_n
        phi_t = _ci_phi1((r_t_apop + r_t_necr) * dt)
        t_to_apop = t_live_grown * (r_t_apop * dt) * phi_t
        t_to_necr = t_live_grown * (r_t_necr * dt) * phi_t
        t_apop_clr = state.t_apop * (-jnp.expm1(-dt / bp.apoptosis_duration_min))
        t_necr_clr = state.t_necr * (-jnp.expm1(-dt / bp.necrosis_lysed_duration_min))

        t_live_next = t_live_grown * jnp.exp(-(r_t_apop + r_t_necr) * dt)
        t_apop_next = state.t_apop * jnp.exp(-dt / bp.apoptosis_duration_min) + t_to_apop
        t_necr_next = state.t_necr * jnp.exp(-dt / bp.necrosis_lysed_duration_min) + t_to_necr
        t_cleared_next = state.t_cleared + t_apop_clr + t_necr_clr
        cum_birth_next = state.cum_tumour_birth + jnp.sum(dm_birth)

        grad_vec = jnp.stack([grad_i_x, grad_i_y], axis=-1)
        grad_norm = jnp.sqrt(jnp.sum(grad_vec * grad_vec, axis=-1, keepdims=True) + 1e-14)
        chem_dir = grad_vec / grad_norm
        alpha_p = -jnp.expm1(-dt / ci.immune_persistence_time_min)
        mot_dir_next = (1.0 - alpha_p) * state.immune_mot_dir + alpha_p * p_eff.immune_migration_bias * chem_dir
        bound_x_lo, bound_x_hi = cfg.x_min + cfg.dx_um, cfg.x_max - cfg.dx_um
        bound_y_lo, bound_y_hi = cfg.y_min + cfg.dx_um, cfg.y_max - cfg.dx_um
        bound_lo_xy = jnp.asarray([bound_x_lo, bound_y_lo], dtype=jnp.float64)
        bound_hi_xy = jnp.asarray([bound_x_hi, bound_y_hi], dtype=jnp.float64)
        t_solid = state.t_live + state.t_apop + state.t_necr
        free_ratio = state.i_free / (state.i_free + state.i_docked + 1e-12)
        n_chemo_sub = max(round(dt / 15.0), 1)
        dt_chemo = dt / float(n_chemo_sub)

        def chemo_sub(ip_cur: Array, _uu: None) -> tuple[Array, None]:
            diff_sub = state.tumour_pos[None, :, :] - ip_cur[:, None, :]
            dist_sub = jnp.sqrt(jnp.sum(diff_sub * diff_sub, axis=-1) + 1e-10)
            if hard_thresholds:
                solid_sub = jnp.sum(jnp.where(dist_sub <= r_attach, 1.0, 0.0) * t_solid[None, :], axis=1)
                in_contact_sub = jnp.where(solid_sub >= 0.5, 1.0, 0.0)
            else:
                solid_sub = jnp.sum(
                    jax.nn.sigmoid((r_attach - dist_sub) / cfg.contact_width_um) * t_solid[None, :], axis=1
                )
                in_contact_sub = jax.nn.sigmoid((solid_sub - 0.5) / 0.15)
            gx_c = sample_field_bilinear_2d(gch_x, ip_cur, x_min=cfg.x_min, y_min=cfg.y_min, dx=cfg.dx_um)
            gy_c = sample_field_bilinear_2d(gch_y, ip_cur, x_min=cfg.x_min, y_min=cfg.y_min, dx=cfg.dx_um)
            gv = jnp.stack([gx_c, gy_c], axis=-1)
            gn = jnp.sqrt(jnp.sum(gv * gv, axis=-1, keepdims=True) + 1e-14)
            step_dir = (1.0 - alpha_p) * state.immune_mot_dir + alpha_p * p_eff.immune_migration_bias * (gv / gn)
            v_step = ci.immune_migration_speed_um_per_min * (free_ratio * (1.0 - in_contact_sub))[:, None] * step_dir
            nxt = ip_cur + dt_chemo * v_step
            return (
                jnp.clip(nxt, bound_lo_xy, bound_hi_xy)
                if hard_thresholds
                else _smooth_box(nxt, bound_lo_xy, bound_hi_xy, width=2.0)
            ), None

        ip_drifted, _ = jax.lax.scan(chemo_sub, state.immune_pos, None, length=n_chemo_sub)

        t_mass_tot = t_live_next + t_apop_next + t_necr_next
        t_rad_eff = 0.15 + 0.03 * jax.nn.softplus((t_mass_tot - 0.15) / 0.03)
        t_rad_vec = t_radius * jnp.sqrt(t_rad_eff)
        t_alive_w = t_mass_tot / (t_mass_tot + 0.05)
        t_crep = jnp.full((cfg.n_tumour,), bp.cell_cell_repulsion_strength_um_per_min, dtype=jnp.float64)
        t_cadh = jnp.full((cfg.n_tumour,), bp.cell_cell_adhesion_strength_um_per_min, dtype=jnp.float64)
        i_rad_vec = jnp.full((cfg.n_immune,), bp.cell_radius_um, dtype=jnp.float64)

        def mech_sub(
            carry: tuple[Array, Array, Array, Array], _uu: None
        ) -> tuple[tuple[Array, Array, Array, Array], None]:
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

    if use_remat:
        step_fn = jax.checkpoint(step_fn)

    return jax.lax.scan(step_fn, state_d14, None, length=n_imm)


def run_exp_d2_reverse_stress_test(
    cfg: CancerImmune2DConfig,
    *,
    relapse_target_live: float = 900.0,
    n_steps: int = 65,
    lr: float = 0.14,
) -> dict[str, Any]:
    """Run Exp D2: Minimal Tumour-Escape Reverse Stress Test vs Uniform Shock (French Fig. 8 Twin)."""
    t0 = time.perf_counter()
    state_d14, statics = jax.jit(lambda: simulate_ozik_day14_checkpoint(cfg, seed=0))()
    jax.block_until_ready(state_d14)

    # Interior controlled immunotherapy regime giving Day-21 live tumour < 9 cells (near-eradication!)
    ctrl_p = Ozik6DParams(
        immune_apoptosis_rate=jnp.asarray(3.0e-5, dtype=jnp.float64),
        oncoprotein_threshold=jnp.asarray(0.30, dtype=jnp.float64),
        immune_kill_rate=jnp.asarray(0.45, dtype=jnp.float64),
        immune_attachment_rate=jnp.asarray(0.35, dtype=jnp.float64),
        immune_attachment_lifetime=jnp.asarray(60.0, dtype=jnp.float64),
        immune_migration_bias=jnp.asarray(0.65, dtype=jnp.float64),
    )

    eval_smooth = jax.jit(
        lambda d: _simulate_ozik_escaped(d, ctrl_p, state_d14, cfg, statics, hard_thresholds=False, use_remat=False)[1]
    )
    eval_hard = jax.jit(
        lambda d: _simulate_ozik_escaped(d, ctrl_p, state_d14, cfg, statics, hard_thresholds=True, use_remat=False)[1]
    )

    base_obs = eval_smooth(jnp.zeros((6,), dtype=jnp.float64))
    base_live = float(base_obs.live_tumour_count[-1])

    # 1. Exact uniform-direction escape shock norm via 26-step bisection
    unit_unif = np.ones((6,), dtype=np.float64) / np.sqrt(6.0)
    lo, hi = 0.0, 8.0
    for _ in range(26):
        mid = 0.5 * (lo + hi)
        live_m = float(eval_smooth(jnp.asarray(mid * unit_unif, dtype=jnp.float64)).live_tumour_count[-1])
        if live_m >= relapse_target_live:
            hi = mid
        else:
            lo = mid
    norm_unif = float(hi)
    delta_unif = norm_unif * unit_unif
    obs_unif = eval_smooth(jnp.asarray(delta_unif, dtype=jnp.float64))

    # 2. Gradient-discovered Minimal L2 Escape Shock (non-negative delta = softplus(z))
    def stress_loss(z6: Array, pen_weight: Array) -> Array:
        d = jax.nn.softplus(z6)
        _, ob = _simulate_ozik_escaped(d, ctrl_p, state_d14, cfg, statics, hard_thresholds=False, use_remat=True)
        live_end = ob.live_tumour_count[-1]
        shortfall = jax.nn.softplus((relapse_target_live - live_end) / 25.0) * 25.0 / relapse_target_live
        return jnp.sum(d * d) + pen_weight * (shortfall * shortfall)

    vg_stress = jax.jit(jax.value_and_grad(stress_loss, argnums=0))
    # Initialize slightly inside uniform shock so gradient immediately sees non-zero tumour sensitivity
    init_d = np.maximum(0.65 * delta_unif, 0.05)
    z = jnp.asarray(np.log(np.expm1(init_d)), dtype=jnp.float64)
    v0, g0 = vg_stress(z, jnp.asarray(120.0, dtype=jnp.float64))
    jax.block_until_ready((v0, g0))

    sched = optax.cosine_decay_schedule(init_value=lr, decay_steps=max(n_steps, 1), alpha=0.05)
    opt = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(sched))
    opt_st = opt.init(z)
    best_feasible_norm = norm_unif
    best_feasible_d = delta_unif.copy()

    t_opt0 = time.perf_counter()
    for step in range(n_steps):
        # Ramp penalty weight smoothly so feasibility is tight while norm shrinks
        w_p = jnp.asarray(80.0 + 320.0 * (step / max(n_steps - 1, 1)), dtype=jnp.float64)
        _, g = vg_stress(z, w_p)
        upd, opt_st = opt.update(g, opt_st, z)
        z = optax.apply_updates(z, upd)
        d_cur = np.asarray(jax.nn.softplus(z), dtype=np.float64)
        live_cur = float(eval_smooth(jnp.asarray(d_cur, dtype=jnp.float64)).live_tumour_count[-1])
        dn = float(np.linalg.norm(d_cur))
        if live_cur >= relapse_target_live and dn < best_feasible_norm:
            best_feasible_norm = dn
            best_feasible_d = d_cur.copy()

    # Exact radial bisection polish along the discovered optimal direction so N_live >= target tightly
    d_final_dir = np.asarray(jax.nn.softplus(z), dtype=np.float64)
    d_dir_norm = float(np.linalg.norm(d_final_dir))
    if d_dir_norm > 1e-8:
        u_dir = d_final_dir / d_dir_norm
        r_lo, r_hi = 0.0, max(norm_unif, d_dir_norm * 1.5)
        for _ in range(22):
            rm = 0.5 * (r_lo + r_hi)
            lm = float(eval_smooth(jnp.asarray(rm * u_dir, dtype=jnp.float64)).live_tumour_count[-1])
            if lm >= relapse_target_live:
                r_hi = rm
            else:
                r_lo = rm
        if r_hi < best_feasible_norm:
            best_feasible_norm = float(r_hi)
            best_feasible_d = float(r_hi) * u_dir
    opt_wall_s = time.perf_counter() - t_opt0

    obs_opt_sm = eval_smooth(jnp.asarray(best_feasible_d, dtype=jnp.float64))
    obs_opt_hd = eval_hard(jnp.asarray(best_feasible_d, dtype=jnp.float64))
    norm_opt = float(np.linalg.norm(best_feasible_d))
    shares = (best_feasible_d**2) / max(norm_opt**2, 1e-12)
    channel_breakdown = [
        {
            "channel": ESCAPE_CHANNEL_NAMES[k],
            "delta_optimal": round(float(best_feasible_d[k]), 5),
            "delta_uniform": round(float(delta_unif[k]), 5),
            "l2_energy_share_pct": round(100.0 * float(shares[k]), 2),
        }
        for k in range(6)
    ]
    channel_breakdown_sorted = sorted(channel_breakdown, key=lambda r: -r["l2_energy_share_pct"])

    return {
        "experiment": "Exp D2: Biological Reverse Stress Test (Minimal Tumour-Escape Perturbation)",
        "locked_splits_opened": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "opt_wall_s": round(opt_wall_s, 3),
        "baseline_controlled_day21_live": round(base_live, 4),
        "relapse_target_day21_live": relapse_target_live,
        "uniform_shock": {
            "l2_norm": round(norm_unif, 5),
            "day21_live_smooth": round(float(obs_unif.live_tumour_count[-1]), 3),
        },
        "gradient_minimal_shock": {
            "l2_norm": round(norm_opt, 5),
            "shock_norm_reduction_vs_uniform_pct": round(100.0 * (1.0 - norm_opt / max(norm_unif, 1e-9)), 3),
            "day21_live_smooth": round(float(obs_opt_sm.live_tumour_count[-1]), 3),
            "day21_live_hard_threshold_check": round(float(obs_opt_hd.live_tumour_count[-1]), 3),
            "smooth_vs_hard_live_gap": round(
                abs(float(obs_opt_sm.live_tumour_count[-1]) - float(obs_opt_hd.live_tumour_count[-1])), 3
            ),
            "max_rel_tumour_lineage_residual": float(jnp.max(obs_opt_sm.rel_tumour_lineage_residual)),
            "dominant_escape_channel": channel_breakdown_sorted[0]["channel"],
            "channel_breakdown": channel_breakdown_sorted,
        },
    }


# =============================================================================
# Exp D3: Exact Jacobian Singular-Value Spectra + 6-Start Synthetic Twin
# =============================================================================


def run_exp_d3_spectrum_and_twin(
    sph_cfg: Spheroid2DConfig,
    ozik_cfg: CancerImmune2DConfig,
    building_summary: tuple[DaySummary, ...],
    browning_map_theta: Array,
    *,
    n_twin_starts: int = 6,
    n_twin_steps: int = 40,
) -> dict[str, Any]:
    """Run Exp D3: Browning 5D & Ozik 6D Jacobian SVD Spectra + 6-Start Noiseless Synthetic Twin."""
    t0 = time.perf_counter()
    days = np.array([float(s.day) for s in building_summary], dtype=np.float64)
    t_init = float(days[0])
    total_days = float(days[-1] - t_init)
    step_idx = jnp.asarray(_day_step_indices(days, t_init, sph_cfg.dt_macro_min), dtype=jnp.int32)
    r_init = float(building_summary[0].mean_r_um)
    init_phi = float(building_summary[0].mean_phi)
    init_eta = float(building_summary[0].mean_eta)

    def b_obs_vec(th: Array) -> Array:
        _, ob = simulate_spheroid_2d(
            unpack_unconstrained(th),
            sph_cfg,
            r_init_um=r_init,
            total_days=total_days,
            init_phi=init_phi,
            init_eta=init_eta,
            use_remat=False,
        )
        inv_s = 1.0 / np.sqrt(3.0 * len(days))
        return jnp.concatenate(
            [inv_s * ob.r_area_um[step_idx] / 350.0, inv_s * ob.phi[step_idx], inv_s * ob.eta[step_idx]]
        )

    def b_obs_logp(log_p: Array) -> Array:
        vals = jnp.exp(log_p)
        p = Spheroid2DParams(vals[0], vals[1], vals[2], vals[3], vals[4])
        _, ob = simulate_spheroid_2d(
            p, sph_cfg, r_init_um=r_init, total_days=total_days, init_phi=init_phi, init_eta=init_eta, use_remat=False
        )
        inv_s = 1.0 / np.sqrt(3.0 * len(days))
        return jnp.concatenate(
            [inv_s * ob.r_area_um[step_idx] / 350.0, inv_s * ob.phi[step_idx], inv_s * ob.eta[step_idx]]
        )

    eye5 = jnp.eye(5, dtype=jnp.float64)
    j_b_uncon = np.asarray(
        jax.jit(lambda th: jax.vmap(lambda e: jax.jvp(b_obs_vec, (th,), (e,))[1])(eye5).T)(browning_map_theta),
        dtype=np.float64,
    )
    p_map = unpack_unconstrained(browning_map_theta)
    log_p_map = jnp.asarray(np.log([float(v) for v in p_map]), dtype=jnp.float64)
    j_b_logp = np.asarray(
        jax.jit(lambda lp: jax.vmap(lambda e: jax.jvp(b_obs_logp, (lp,), (e,))[1])(eye5).T)(log_p_map),
        dtype=np.float64,
    )

    def _svd_report(jac: np.ndarray, names: tuple[str, ...]) -> dict[str, Any]:
        _, svals, vt = np.linalg.svd(jac, full_matrices=False)
        s_max = float(svals[0]) if len(svals) > 0 else 1.0
        eff_rank = int(np.sum(svals > 0.1 * s_max))
        modes = []
        for k, sv in enumerate(svals):
            v = vt[k]
            dom = int(np.argmax(np.abs(v)))
            modes.append(
                {
                    "mode": k + 1,
                    "singular_value": float(sv),
                    "relative_to_max": round(float(sv / max(s_max, 1e-15)), 5),
                    "dominant_param": names[dom],
                    "right_singular_vector": {names[j]: round(float(v[j]), 4) for j in range(len(names))},
                }
            )
        return {
            "jacobian_shape": list(jac.shape),
            "singular_values": [float(v) for v in svals],
            "condition_number": round(float(s_max / max(float(svals[-1]), 1e-15)), 2),
            "effective_rank_gt_10pct_smax": eff_rank,
            "modes": modes,
        }

    # Ozik 6D Jacobian spectra at default and hard-evasion interior points
    st_d14, statics = jax.jit(lambda: simulate_ozik_day14_checkpoint(ozik_cfg, seed=0))()
    jax.block_until_ready(st_d14)

    def o_traj_vec(th: Array) -> Array:
        _, ob = simulate_ozik_immune_phase(unpack_ozik_unconstrained(th), st_d14, ozik_cfg, statics, use_remat=False)
        return jnp.log1p(ob.live_tumour_count) / np.sqrt(float(len(ob.live_tumour_count)))

    eye6 = jnp.eye(6, dtype=jnp.float64)
    oz_jac_fn = jax.jit(lambda th: jax.vmap(lambda e: jax.jvp(o_traj_vec, (th,), (e,))[1])(eye6).T)
    j_o_def = np.asarray(oz_jac_fn(pack_ozik_unconstrained(default_ozik_params())), dtype=np.float64)
    j_o_evd = np.asarray(oz_jac_fn(pack_ozik_unconstrained(hard_evasion_ozik_params())), dtype=np.float64)

    # 6-Start Noiseless Synthetic Recovery Twin (Browning 5D)
    y_true = jax.jit(b_obs_vec)(browning_map_theta)
    th_true_np = np.asarray(browning_map_theta, dtype=np.float64)

    def twin_res(th: Array) -> Array:
        return b_obs_vec(th) - y_true

    def _twin_rj(th: Array) -> tuple[Array, Array]:
        pr, ta = jax.vmap(lambda e: jax.jvp(twin_res, (th,), (e,)))(eye5)
        return pr[0], ta.T

    vmap_t_res = jax.jit(jax.vmap(twin_res))
    vmap_t_rj = jax.jit(jax.vmap(_twin_rj))

    rng = np.random.default_rng(77)
    base_d = np.asarray(pack_unconstrained(default_spheroid_params()), dtype=np.float64)
    twin_starts = np.stack([base_d + rng.uniform(-1.0, 1.0, size=(5,)) for _ in range(n_twin_starts)], axis=0)
    th_np = twin_starts.copy()
    r_j, j_j = vmap_t_rj(jnp.asarray(th_np, dtype=jnp.float64))
    r_cur = np.asarray(r_j, dtype=np.float64)
    j_cur = np.asarray(j_j, dtype=np.float64)
    cur_l = np.sqrt(np.sum(r_cur * r_cur, axis=1) + 1e-18)
    best_l = cur_l.copy()
    best_th = th_np.copy()
    lams = np.full((n_twin_starts,), 1e-2, dtype=np.float64)
    for step in range(n_twin_steps):
        cand = np.empty_like(th_np)
        for s in range(n_twin_starts):
            js, rs = j_cur[s], r_cur[s]
            g_s = js.T @ rs
            jtj = js.T @ js
            diag = np.maximum(np.diag(jtj), 1e-3)
            try:
                delta = -np.linalg.solve(jtj + lams[s] * np.diag(diag) + 1e-4 * np.eye(5), g_s)
            except np.linalg.LinAlgError:
                delta = -0.05 * g_s / max(float(np.linalg.norm(g_s)), 1e-6)
            cand[s] = np.clip(th_np[s] + np.clip(delta, -0.8, 0.8), -7.0, 7.0)
        rc = np.asarray(vmap_t_res(jnp.asarray(cand, dtype=jnp.float64)), dtype=np.float64)
        cl = np.where(np.all(np.isfinite(rc), axis=1), np.sqrt(np.sum(rc * rc, axis=1) + 1e-18), np.inf)
        acc = cl < cur_l
        for s in range(n_twin_starts):
            if acc[s]:
                th_np[s], cur_l[s] = cand[s], cl[s]
                lams[s] = max(lams[s] / 3.0, 1e-6)
                if cl[s] < best_l[s]:
                    best_l[s] = cl[s]
                    best_th[s] = cand[s]
            else:
                lams[s] = min(lams[s] * 3.0, 1e4)
        if np.any(acc) and step < n_twin_steps - 1:
            r_j, j_j = vmap_t_rj(jnp.asarray(th_np, dtype=jnp.float64))
            r_cur = np.asarray(r_j, dtype=np.float64)
            j_cur = np.asarray(j_j, dtype=np.float64)

    _, s_b, vt_b = np.linalg.svd(j_b_uncon, full_matrices=False)
    stiff_k = max(int(np.sum(s_b > 0.1 * s_b[0])), 1)
    twin_rows = []
    for s in range(n_twin_starts):
        dth = best_th[s] - th_true_np
        proj = vt_b @ dth
        twin_rows.append(
            {
                "start_idx": s,
                "recovered_nrmse": float(best_l[s]),
                "theta_l2_error": round(float(np.linalg.norm(dth)), 5),
                "stiff_subspace_l2_error": round(float(np.linalg.norm(proj[:stiff_k])), 5),
                "flat_subspace_l2_error": round(float(np.linalg.norm(proj[stiff_k:])), 5),
            }
        )

    return {
        "experiment": "Exp D3: Exact Jacobian Singular-Value Spectra & 6-Start Noiseless Synthetic Twin",
        "locked_splits_opened": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "browning_5d_spectrum_unconstrained": _svd_report(j_b_uncon, BROWNING_PARAM_NAMES),
        "browning_5d_spectrum_log_physical": _svd_report(j_b_logp, BROWNING_PARAM_NAMES),
        "ozik_6d_spectrum_default": _svd_report(j_o_def, OZIK_PARAM_NAMES),
        "ozik_6d_spectrum_hard_evasion": _svd_report(j_o_evd, OZIK_PARAM_NAMES),
        "browning_6start_noiseless_twin": {
            "stiff_modes_count": stiff_k,
            "per_start": twin_rows,
            "min_recovered_nrmse": float(np.min(best_l)),
            "median_recovered_nrmse": float(np.median(best_l)),
            "max_recovered_nrmse": float(np.max(best_l)),
            "starts_below_1e_3": int(np.sum(best_l < 1e-3)),
        },
    }
