"""Speed, Hard-vs-Smooth AD, Same-GPU CMA-ES, Scaling, and Black-Box Foil Suite (Exp S1-S3, F2).

Follows Multi-Agent Differentiable Simulators (arXiv:2612.22657) Section 5.1 (hard-floor vs
smooth-surrogate gradient cosine and sign flips, same-GPU CMA-ES at 1x/3x/10x wall time, horizon
and agent-count scaling) and Section 5.2 (10-seed black-box Neural ODE and GRU-RNN forecasting foils).
"""

from __future__ import annotations

import subprocess
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from physicell_mads.ablations.confinement import _day_step_indices, score_unconstrained_spheroid_rmse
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
    default_ozik_params,
    hard_evasion_ozik_params,
    pack_ozik_unconstrained,
    simulate_ozik_day14_checkpoint,
    simulate_ozik_immune_phase,
    unpack_ozik_unconstrained,
)
from physicell_mads.cancer_immune_2d import _phi1 as _ci_phi1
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
    _v3_bidirectional_tree_mitosis,
    default_spheroid_params,
    make_initial_spheroid_state,
    pack_unconstrained,
    simulate_spheroid_2d,
    unpack_unconstrained,
)

jax.config.update("jax_enable_x64", True)

Array = jax.Array


def query_hw_memory() -> dict[str, Any]:
    """Query physical GPU VRAM (NVML) separately from JAX allocator pool."""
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


# =============================================================================
# Exp S1: Hard-Threshold Verbatim PhysiCell vs Smooth MADS Gradient Alignment
# =============================================================================


def simulate_spheroid_hard_threshold(
    params: Spheroid2DParams,
    cfg: Spheroid2DConfig,
    r_init_um: float,
    total_days: float,
    *,
    init_phi: float = 0.0,
    init_eta: float = 0.0,
    use_remat: bool = True,
) -> tuple[Spheroid2DState, Spheroid2DObs]:
    """Verbatim PhysiCell hard-threshold spheroid (step arrest, hard O2 clip ramps)."""
    bp = PHYSICELL_BIOPHYSICS
    n_steps = round(total_days * 24.0 * 60.0 / cfg.dt_macro_min)
    state0, statics = make_initial_spheroid_state(cfg, r_init_um, init_phi=init_phi, init_eta=init_eta)
    obs0 = _compute_observables(state0, statics)

    r_parcel = float(statics["r_parcel_um"])
    v_parcel = float(statics["v_parcel_um3"])
    bud_dirs = statics["bud_dirs"]
    bud_schedule = statics["bud_schedule"]
    a_x_inv, a_y_inv = statics["a_x_inv"], statics["a_y_inv"]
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

        # Verbatim PhysiCell hard thresholds: step indicator for G1 arrest & hard clip ramps!
        m_p = jnp.clip((po2_cells - o2_prolif_th) / jnp.maximum(o2_sat - o2_prolif_th, 1.0), 0.0, 1.0)
        m_n = jnp.clip((o2_necr_th - po2_cells) / (o2_necr_th - o2_necr_max), 0.0, 1.0)
        is_arrested = jnp.where(po2_cells < o2_prolif_th, 1.0, 0.0)

        dt = cfg.dt_macro_min
        m_tot_cur = state.m_prolif + state.m_arrest + state.m_necr
        active_prolif = jnp.where(m_tot_cur > 0.25, m_tot_cur / (m_tot_cur + 0.05), 0.0)
        dm_birth = state.m_prolif * jnp.expm1(params.prolif_rate_per_min * m_p * active_prolif * dt)
        m_p_grown = state.m_prolif + dm_birth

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
        m_rad_eff = jnp.maximum(m_tissue, r_floor2)
        radii = r_parcel * jnp.sqrt(m_rad_eff)
        alive_mech = jnp.where(m_tissue > 0.15, m_tissue / (m_tissue + 0.05), 0.0)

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
            peak_r2 = jnp.max(r2)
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


def simulate_ozik_hard_threshold(
    params: Ozik6DParams,
    state_d14: CancerImmune2DState,
    cfg: CancerImmune2DConfig,
    statics: dict[str, Array | float],
    *,
    use_remat: bool = True,
) -> tuple[CancerImmune2DState, CancerImmune2DObs]:
    """Verbatim PhysiCell hard-threshold Ozik immune phase (``dist <= 18 um``, hard clip antigen)."""
    bp = PHYSICELL_BIOPHYSICS
    ci = CANCER_IMMUNE_2D_DEFAULTS
    n_imm = round(cfg.immune_days * 24.0 * 60.0 / cfg.dt_macro_min)
    onco = statics["oncoprotein"]
    ax_o2, ay_o2 = statics["ax_o2"], statics["ay_o2"]
    ax_ch, ay_ch = statics["ax_ch"], statics["ay_ch"]
    assert isinstance(onco, jax.Array)
    assert isinstance(ax_o2, jax.Array) and isinstance(ay_o2, jax.Array)
    assert isinstance(ax_ch, jax.Array) and isinstance(ay_ch, jax.Array)
    t_radius = float(statics["t_radius"])
    t_vol = float(statics["t_vol"])
    i_vol = float(statics["i_vol"])

    def step_fn(state: CancerImmune2DState, _u: None) -> tuple[CancerImmune2DState, CancerImmune2DObs]:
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
        # Verbatim PhysiCell hard contact cutoff (dist <= 18 um) & hard antigen clip!
        k_contact = jnp.where(dist_it <= r_attach, 1.0, 0.0)
        denom_onco = jnp.maximum(ci.oncoprotein_saturation - params.oncoprotein_threshold, 0.1)
        antigen_t = jnp.clip((onco - params.oncoprotein_threshold) / denom_onco, 0.0, 1.0)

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
        i_apop_clr = state.i_apop * (-jnp.expm1(-dt / bp.apoptosis_duration_min))

        i_free_next = state.i_free * jnp.exp(-(r_att + r_i_apop) * dt) + dock_to_free
        i_docked_next = state.i_docked * jnp.exp(-(r_det + r_i_apop) * dt) + free_to_dock
        i_apop_next = state.i_apop * jnp.exp(-dt / bp.apoptosis_duration_min) + free_to_apop + dock_to_apop
        i_cleared_next = state.i_cleared + i_apop_clr

        i_scale = float(statics["i_scale"]) / float(statics["area_scale"])
        r_kill_t = params.immune_kill_rate * antigen_t * jnp.sum(attach_matrix, axis=0) * i_scale

        m_p = jnp.clip(
            (po2_t - bp.o2_proliferation_threshold_mmhg)
            / (bp.o2_proliferation_saturation_physioxic_mmhg - bp.o2_proliferation_threshold_mmhg),
            0.0,
            1.0,
        )
        m_n = jnp.clip(
            (bp.o2_necrosis_threshold_mmhg - po2_t) / (bp.o2_necrosis_threshold_mmhg - bp.o2_necrosis_max_mmhg),
            0.0,
            1.0,
        )
        cap_factor = jnp.where(state.t_live < 3.5, 1.0, 0.0)
        dm_birth = state.t_live * jnp.expm1(bp.live_division_rate_per_min * onco * m_p * cap_factor * dt)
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
        mot_dir_next = (1.0 - alpha_p) * state.immune_mot_dir + alpha_p * params.immune_migration_bias * chem_dir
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
            solid_sub = jnp.sum(jnp.where(dist_sub <= r_attach, 1.0, 0.0) * t_solid[None, :], axis=1)
            in_contact_sub = jnp.where(solid_sub >= 0.5, 1.0, 0.0)
            gx_c = sample_field_bilinear_2d(gch_x, ip_cur, x_min=cfg.x_min, y_min=cfg.y_min, dx=cfg.dx_um)
            gy_c = sample_field_bilinear_2d(gch_y, ip_cur, x_min=cfg.x_min, y_min=cfg.y_min, dx=cfg.dx_um)
            gv = jnp.stack([gx_c, gy_c], axis=-1)
            gn = jnp.sqrt(jnp.sum(gv * gv, axis=-1, keepdims=True) + 1e-14)
            step_dir = (1.0 - alpha_p) * state.immune_mot_dir + alpha_p * params.immune_migration_bias * (gv / gn)
            v_step = ci.immune_migration_speed_um_per_min * (free_ratio * (1.0 - in_contact_sub))[:, None] * step_dir
            return jnp.clip(ip_cur + dt_chemo * v_step, bound_lo_xy, bound_hi_xy), None

        ip_drifted, _ = jax.lax.scan(chemo_sub, state.immune_pos, None, length=n_chemo_sub)

        t_mass_tot = t_live_next + t_apop_next + t_necr_next
        t_rad_vec = t_radius * jnp.sqrt(jnp.maximum(t_mass_tot, 0.15))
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


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-15 or nb < 1e-15:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _sign_flips(g_est: np.ndarray, g_ref: np.ndarray, tol: float = 1e-5) -> tuple[int, int]:
    active = np.abs(g_ref) > tol
    n_active = int(np.sum(active))
    flips = int(np.sum(active & (np.sign(g_est) != np.sign(g_ref))))
    return flips, n_active


def run_exp_s1_hard_vs_smooth_and_timing(
    sph_cfg: Spheroid2DConfig,
    ozik_cfg: CancerImmune2DConfig,
    building_summary: tuple[DaySummary, ...],
    *,
    n_probes: int = 12,
) -> dict[str, Any]:
    """Run Exp S1: Hard-threshold vs smooth gradient cosine/flips + fwd/rev/JVP/FD timing."""
    t0 = time.perf_counter()
    days = np.array([float(s.day) for s in building_summary], dtype=np.float64)
    t_init = float(days[0])
    total_days = float(days[-1] - t_init)
    step_idx = jnp.asarray(_day_step_indices(days, t_init, sph_cfg.dt_macro_min), dtype=jnp.int32)
    r_init = float(building_summary[0].mean_r_um)
    init_phi = float(building_summary[0].mean_phi)
    init_eta = float(building_summary[0].mean_eta)
    obs_r = jnp.asarray([s.mean_r_um for s in building_summary], dtype=jnp.float64)
    obs_phi = jnp.asarray([s.mean_phi for s in building_summary], dtype=jnp.float64)
    obs_eta = jnp.asarray([s.mean_eta for s in building_summary], dtype=jnp.float64)

    def b_loss_smooth(th: Array, *, use_remat: bool = True) -> Array:
        _, ob = simulate_spheroid_2d(
            unpack_unconstrained(th),
            sph_cfg,
            r_init_um=r_init,
            total_days=total_days,
            init_phi=init_phi,
            init_eta=init_eta,
            use_remat=use_remat,
        )
        mse = (
            jnp.mean(((ob.r_area_um[step_idx] - obs_r) / 350.0) ** 2)
            + jnp.mean((ob.phi[step_idx] - obs_phi) ** 2)
            + jnp.mean((ob.eta[step_idx] - obs_eta) ** 2)
        ) / 3.0
        return jnp.sqrt(mse + 1e-18)

    def b_loss_hard(th: Array, *, use_remat: bool = True) -> Array:
        _, ob = simulate_spheroid_hard_threshold(
            unpack_unconstrained(th),
            sph_cfg,
            r_init_um=r_init,
            total_days=total_days,
            init_phi=init_phi,
            init_eta=init_eta,
            use_remat=use_remat,
        )
        mse = (
            jnp.mean(((ob.r_area_um[step_idx] - obs_r) / 350.0) ** 2)
            + jnp.mean((ob.phi[step_idx] - obs_phi) ** 2)
            + jnp.mean((ob.eta[step_idx] - obs_eta) ** 2)
        ) / 3.0
        return jnp.sqrt(mse + 1e-18)

    # Compile & time Browning 5D: fwd, rev(remat), 5-way jvp, central FD (10 fwd)
    eye5 = jnp.eye(5, dtype=jnp.float64)
    b_fwd = jax.jit(lambda th: b_loss_smooth(th, use_remat=False))
    b_rev = jax.jit(jax.value_and_grad(lambda th: b_loss_smooth(th, use_remat=True)))
    b_jvp = jax.jit(
        lambda th: jax.vmap(lambda e: jax.jvp(lambda t: b_loss_smooth(t, use_remat=False), (th,), (e,)))(eye5)
    )
    b_hard_fwd = jax.jit(lambda th: b_loss_hard(th, use_remat=False))
    b_hard_rev = jax.jit(jax.value_and_grad(lambda th: b_loss_hard(th, use_remat=True)))

    th_b0 = pack_unconstrained(default_spheroid_params())
    jax.block_until_ready(b_fwd(th_b0))
    jax.block_until_ready(b_rev(th_b0))
    jax.block_until_ready(b_jvp(th_b0))

    def _time_fn(fn, arg, reps: int = 3) -> float:
        times = []
        for _ in range(reps):
            ts = time.perf_counter()
            out = fn(arg)
            jax.block_until_ready(out)
            times.append(time.perf_counter() - ts)
        return float(np.median(times))

    b_fwd_s = _time_fn(b_fwd, th_b0)
    b_rev_s = _time_fn(b_rev, th_b0)
    b_jvp_s = _time_fn(b_jvp, th_b0)

    # Probe Browning hard vs smooth gradient alignment across n_probes interior points
    rng = np.random.default_rng(2026)
    b_probes = [np.asarray(th_b0, dtype=np.float64) + rng.uniform(-1.2, 1.2, size=(5,)) for _ in range(n_probes)]
    vmap_b_sm = jax.jit(jax.vmap(b_fwd))
    vmap_b_hd = jax.jit(jax.vmap(b_hard_fwd))

    def _central_fd_batch(vmap_fn, pts: list[np.ndarray], eps: float, chunk_sz: int = 12) -> np.ndarray:
        dim = len(pts[0])
        all_p = []
        for x in pts:
            for j in range(dim):
                xp = x.copy()
                xm = x.copy()
                xp[j] += eps
                xm[j] -= eps
                all_p.append(xp)
                all_p.append(xm)
        arr = np.stack(all_p, axis=0)
        n_tot = len(arr)
        n_pad = ((n_tot + chunk_sz - 1) // chunk_sz) * chunk_sz
        if n_pad > n_tot:
            arr = np.concatenate([arr, np.repeat(arr[-1:], n_pad - n_tot, axis=0)], axis=0)
        chunks = []
        for st in range(0, n_pad, chunk_sz):
            out_c = vmap_fn(jnp.asarray(arr[st : st + chunk_sz], dtype=jnp.float64))
            jax.block_until_ready(out_c)
            chunks.append(np.asarray(out_c, dtype=np.float64))
        vals = np.concatenate(chunks, axis=0)[:n_tot]
        grads = np.empty((len(pts), dim), dtype=np.float64)
        idx = 0
        for i in range(len(pts)):
            for j in range(dim):
                grads[i, j] = (vals[idx] - vals[idx + 1]) / (2.0 * eps)
                idx += 2
        return grads

    b_g_sm_fd = _central_fd_batch(vmap_b_sm, b_probes, eps=1e-4)
    b_g_hd_fd = _central_fd_batch(vmap_b_hd, b_probes, eps=2e-2)  # wide enough to cross cell thresholds!
    b_g_sm_ad = np.stack([np.asarray(b_rev(jnp.asarray(x))[1], dtype=np.float64) for x in b_probes], axis=0)
    b_g_hd_ad = np.stack([np.asarray(b_hard_rev(jnp.asarray(x))[1], dtype=np.float64) for x in b_probes], axis=0)
    b_l_sm = np.asarray(vmap_b_sm(jnp.asarray(np.stack(b_probes))), dtype=np.float64)
    b_l_hd = np.asarray(vmap_b_hd(jnp.asarray(np.stack(b_probes))), dtype=np.float64)

    def _summarize_alignment(g_sm_ad, g_sm_fd, g_hd_ad, g_hd_fd, l_sm, l_hd) -> dict[str, Any]:
        cos_sm_sm = [_cosine(a, b) for a, b in zip(g_sm_ad, g_sm_fd, strict=True)]
        cos_hd_hd = [_cosine(a, b) for a, b in zip(g_hd_ad, g_hd_fd, strict=True)]
        cos_sm_hd = [_cosine(a, b) for a, b in zip(g_sm_ad, g_hd_fd, strict=True)]
        flips_sm_sm = sum(_sign_flips(a, b)[0] for a, b in zip(g_sm_ad, g_sm_fd, strict=True))
        act_sm_sm = sum(_sign_flips(a, b)[1] for a, b in zip(g_sm_ad, g_sm_fd, strict=True))
        flips_hd_hd = sum(_sign_flips(a, b)[0] for a, b in zip(g_hd_ad, g_hd_fd, strict=True))
        act_hd_hd = sum(_sign_flips(a, b)[1] for a, b in zip(g_hd_ad, g_hd_fd, strict=True))
        flips_sm_hd = sum(_sign_flips(a, b)[0] for a, b in zip(g_sm_ad, g_hd_fd, strict=True))
        zeroed_hd = int(np.sum((np.abs(g_hd_ad) < 1e-10) & (np.abs(g_hd_fd) > 1e-5)))
        return {
            "n_probes": len(g_sm_ad),
            "n_total_components": int(g_sm_ad.size),
            "smooth_ad_vs_smooth_fd_mean_cosine": round(float(np.mean(cos_sm_sm)), 6),
            "smooth_ad_vs_smooth_fd_min_cosine": round(float(np.min(cos_sm_sm)), 6),
            "smooth_ad_vs_smooth_fd_sign_flips": int(flips_sm_sm),
            "smooth_ad_vs_smooth_fd_active_components": int(act_sm_sm),
            "hard_ad_vs_hard_fd_mean_cosine": round(float(np.mean(cos_hd_hd)), 6),
            "hard_ad_vs_hard_fd_min_cosine": round(float(np.min(cos_hd_hd)), 6),
            "hard_ad_vs_hard_fd_sign_flips": int(flips_hd_hd),
            "hard_ad_vs_hard_fd_active_components": int(act_hd_hd),
            "hard_ad_zeroed_components": zeroed_hd,
            "smooth_ad_vs_hard_fd_mean_cosine": round(float(np.mean(cos_sm_hd)), 6),
            "smooth_ad_vs_hard_fd_sign_flips": int(flips_sm_hd),
            "mean_abs_primal_gap_smooth_vs_hard": round(float(np.mean(np.abs(l_sm - l_hd))), 6),
        }

    # Ozik 6D hard vs smooth + timing
    st_d14, statics = jax.jit(lambda: simulate_ozik_day14_checkpoint(ozik_cfg, seed=0))()
    jax.block_until_ready(st_d14)

    def o_loss_smooth(th: Array, *, use_remat: bool = True) -> Array:
        _, ob = simulate_ozik_immune_phase(
            unpack_ozik_unconstrained(th), st_d14, ozik_cfg, statics, use_remat=use_remat
        )
        return jnp.log1p(ob.live_tumour_count[-1])

    def o_loss_hard(th: Array, *, use_remat: bool = True) -> Array:
        _, ob = simulate_ozik_hard_threshold(
            unpack_ozik_unconstrained(th), st_d14, ozik_cfg, statics, use_remat=use_remat
        )
        return jnp.log1p(ob.live_tumour_count[-1])

    eye6 = jnp.eye(6, dtype=jnp.float64)
    o_fwd = jax.jit(lambda th: o_loss_smooth(th, use_remat=False))
    o_rev = jax.jit(jax.value_and_grad(lambda th: o_loss_smooth(th, use_remat=True)))
    o_jvp = jax.jit(
        lambda th: jax.vmap(lambda e: jax.jvp(lambda t: o_loss_smooth(t, use_remat=False), (th,), (e,)))(eye6)
    )
    o_hard_fwd = jax.jit(lambda th: o_loss_hard(th, use_remat=False))
    o_hard_rev = jax.jit(jax.value_and_grad(lambda th: o_loss_hard(th, use_remat=True)))

    th_o0 = pack_ozik_unconstrained(hard_evasion_ozik_params())
    jax.block_until_ready(o_fwd(th_o0))
    jax.block_until_ready(o_rev(th_o0))
    jax.block_until_ready(o_jvp(th_o0))

    o_fwd_s = _time_fn(o_fwd, th_o0)
    o_rev_s = _time_fn(o_rev, th_o0)
    o_jvp_s = _time_fn(o_jvp, th_o0)

    o_probes = [rng.uniform(-1.5, 1.5, size=(6,)) for _ in range(n_probes)]
    o_probes[0] = np.asarray(th_o0, dtype=np.float64)
    vmap_o_sm = jax.jit(jax.vmap(o_fwd))
    vmap_o_hd = jax.jit(jax.vmap(o_hard_fwd))

    o_g_sm_fd = _central_fd_batch(vmap_o_sm, o_probes, eps=1e-4)
    o_g_hd_fd = _central_fd_batch(vmap_o_hd, o_probes, eps=5e-2)
    o_g_sm_ad = np.stack([np.asarray(o_rev(jnp.asarray(x))[1], dtype=np.float64) for x in o_probes], axis=0)
    o_g_hd_ad = np.stack([np.asarray(o_hard_rev(jnp.asarray(x))[1], dtype=np.float64) for x in o_probes], axis=0)
    o_l_sm = np.asarray(vmap_o_sm(jnp.asarray(np.stack(o_probes))), dtype=np.float64)
    o_l_hd = np.asarray(vmap_o_hd(jnp.asarray(np.stack(o_probes))), dtype=np.float64)

    return {
        "experiment": "Exp S1: Hard-Threshold vs Smooth Gradient Alignment & Forward/Reverse/JVP/FD Timing",
        "locked_splits_opened": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "hardware": query_hw_memory(),
        "browning_5d": {
            "timing_s": {
                "forward": round(b_fwd_s, 5),
                "reverse_remat": round(b_rev_s, 5),
                "jvp_5way": round(b_jvp_s, 5),
                "central_fd_10fwd_est": round(10.0 * b_fwd_s, 5),
                "rev_over_fwd": round(b_rev_s / max(b_fwd_s, 1e-9), 3),
                "jvp_over_fwd": round(b_jvp_s / max(b_fwd_s, 1e-9), 3),
                "fd_over_rev": round((10.0 * b_fwd_s) / max(b_rev_s, 1e-9), 3),
                "fd_over_jvp": round((10.0 * b_fwd_s) / max(b_jvp_s, 1e-9), 3),
            },
            "gradient_alignment": _summarize_alignment(b_g_sm_ad, b_g_sm_fd, b_g_hd_ad, b_g_hd_fd, b_l_sm, b_l_hd),
        },
        "ozik_6d": {
            "timing_s": {
                "forward": round(o_fwd_s, 5),
                "reverse_remat": round(o_rev_s, 5),
                "jvp_6way": round(o_jvp_s, 5),
                "central_fd_12fwd_est": round(12.0 * o_fwd_s, 5),
                "rev_over_fwd": round(o_rev_s / max(o_fwd_s, 1e-9), 3),
                "jvp_over_fwd": round(o_jvp_s / max(o_fwd_s, 1e-9), 3),
                "fd_over_rev": round((12.0 * o_fwd_s) / max(o_rev_s, 1e-9), 3),
            },
            "gradient_alignment": _summarize_alignment(o_g_sm_ad, o_g_sm_fd, o_g_hd_ad, o_g_hd_fd, o_l_sm, o_l_hd),
        },
    }


# =============================================================================
# Exp S2: Same-GPU CMA-ES vs Gradient TR-LM / Adam at 1x, 3x, 10x Wall Time
# =============================================================================


class _SingleCMAES:
    """Clean Hansen (2016) (mu, lambda) CMA-ES optimizer in unconstrained float64 coordinates."""

    def __init__(self, x0: np.ndarray, sigma0: float, popsize: int, seed: int, bound: float = 7.0) -> None:
        self.n = len(x0)
        self.lam = int(popsize)
        self.mu = max(self.lam // 2, 2)
        self.bound = float(bound)
        self.rng = np.random.default_rng(seed)

        raw_w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1, dtype=np.float64))
        self.weights = raw_w / np.sum(raw_w)
        self.mueff = float(1.0 / np.sum(self.weights**2))

        self.cc = (4.0 + self.mueff / self.n) / (self.n + 4.0 + 2.0 * self.mueff / self.n)
        self.cs = (self.mueff + 2.0) / (self.n + self.mueff + 5.0)
        self.c1 = 2.0 / ((self.n + 1.3) ** 2 + self.mueff)
        self.cmu = min(
            1.0 - self.c1,
            2.0 * (self.mueff - 2.0 + 1.0 / self.mueff) / ((self.n + 2.0) ** 2 + self.mueff),
        )
        self.damps = 1.0 + 2.0 * max(0.0, np.sqrt((self.mueff - 1.0) / (self.n + 1.0)) - 1.0) + self.cs
        self.chi_n = float(np.sqrt(self.n) * (1.0 - 1.0 / (4.0 * self.n) + 1.0 / (21.0 * self.n * self.n)))

        self.mean = np.asarray(x0, dtype=np.float64).copy()
        self.sigma = float(sigma0)
        self.pc = np.zeros((self.n,), dtype=np.float64)
        self.ps = np.zeros((self.n,), dtype=np.float64)
        self.cov = np.eye(self.n, dtype=np.float64)
        self.eigvals = np.ones((self.n,), dtype=np.float64)
        self.eigvecs = np.eye(self.n, dtype=np.float64)
        self.best_val = float("inf")
        self.best_x = self.mean.copy()
        self.gen = 0

    def ask(self) -> np.ndarray:
        z = self.rng.standard_normal(size=(self.lam, self.n))
        bdz = (z * np.sqrt(np.maximum(self.eigvals, 1e-12))[None, :]) @ self.eigvecs.T
        cand = np.clip(self.mean[None, :] + self.sigma * bdz, -self.bound, self.bound)
        return cand

    def tell(self, xs: np.ndarray, vals: np.ndarray) -> None:
        vals_arr = np.asarray(vals, dtype=np.float64)
        finite_mask = np.isfinite(vals_arr)
        clean_vals = np.where(finite_mask, vals_arr, np.inf)
        order = np.argsort(clean_vals)
        if bool(finite_mask[order[0]]) and clean_vals[order[0]] < self.best_val:
            self.best_val = float(clean_vals[order[0]])
            self.best_x = xs[order[0]].copy()
        if not bool(np.any(finite_mask)):
            return

        top = xs[order[: self.mu]]
        old_mean = self.mean.copy()
        self.mean = np.sum(self.weights[:, None] * top, axis=0)
        y_w = (self.mean - old_mean) / max(self.sigma, 1e-12)

        inv_sqrt_c = self.eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(self.eigvals, 1e-12))) @ self.eigvecs.T
        self.ps = (1.0 - self.cs) * self.ps + np.sqrt(self.cs * (2.0 - self.cs) * self.mueff) * (inv_sqrt_c @ y_w)
        ps_norm = float(np.linalg.norm(self.ps))
        self.gen += 1
        hsig = float(
            ps_norm / np.sqrt(1.0 - (1.0 - self.cs) ** (2 * self.gen)) < (1.4 + 2.0 / (self.n + 1.0)) * self.chi_n
        )
        self.pc = (1.0 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2.0 - self.cc) * self.mueff) * y_w

        artmp = (top - old_mean[None, :]) / max(self.sigma, 1e-12)
        rank_mu = (artmp * self.weights[:, None]).T @ artmp
        self.cov = (
            (1.0 - self.c1 - self.cmu) * self.cov
            + self.c1 * (np.outer(self.pc, self.pc) + (1.0 - hsig) * self.cc * (2.0 - self.cc) * self.cov)
            + self.cmu * rank_mu
        )
        self.cov = 0.5 * (self.cov + self.cov.T) + 1e-10 * np.eye(self.n)
        self.sigma = float(
            np.clip(self.sigma * np.exp((self.cs / self.damps) * (ps_norm / self.chi_n - 1.0)), 1e-4, 3.0)
        )
        evals, evecs = np.linalg.eigh(self.cov)
        self.eigvals = np.maximum(evals, 1e-12)
        self.eigvecs = evecs


def _run_batched_cmaes_timed(
    vmap_primal_fn,
    starts: np.ndarray,
    *,
    popsize: int,
    sigma0: float,
    budgets_s: tuple[float, ...],
    seed_offset: int,
) -> dict[str, Any]:
    """Run ``n_starts`` independent CMA-ES populations simultaneously on GPU up to ``max(budgets_s)``."""
    n_starts = len(starts)
    opts = [_SingleCMAES(starts[i], sigma0=sigma0, popsize=popsize, seed=seed_offset + i) for i in range(n_starts)]

    # Fixed-width chunked GPU evaluator (compiles ONE fast binary, avoids large-batch XLA stalls!)
    chunk_sz = 16

    def _eval_chunked(batch_np: np.ndarray) -> np.ndarray:
        n_tot = len(batch_np)
        n_pad = ((n_tot + chunk_sz - 1) // chunk_sz) * chunk_sz
        arr = (
            batch_np
            if n_pad == n_tot
            else np.concatenate([batch_np, np.repeat(batch_np[-1:], n_pad - n_tot, axis=0)], axis=0)
        )
        parts = []
        for st in range(0, n_pad, chunk_sz):
            vc = vmap_primal_fn(jnp.asarray(arr[st : st + chunk_sz], dtype=jnp.float64))
            jax.block_until_ready(vc)
            parts.append(np.asarray(vc, dtype=np.float64))
        return np.concatenate(parts, axis=0)[:n_tot]

    # Compile fixed-width GPU primal kernel BEFORE starting the clock (exact same protocol as gradient opt!)
    init_batch = np.concatenate([o.ask() for o in opts], axis=0)
    t_c0 = time.perf_counter()
    _ = _eval_chunked(init_batch[: min(chunk_sz, len(init_batch))])
    compile_s = time.perf_counter() - t_c0

    # Evaluate exact starting points (generation 0)
    init_starts_v = _eval_chunked(starts)
    for i, o in enumerate(opts):
        if np.isfinite(init_starts_v[i]):
            o.best_val = float(init_starts_v[i])

    max_budget = float(max(budgets_s))
    snapshots: dict[str, dict[str, Any]] = {}
    recorded = set()
    total_evals = 0
    gens = 0

    t0 = time.perf_counter()
    while True:
        elapsed = time.perf_counter() - t0
        for b in budgets_s:
            if b not in recorded and elapsed >= b:
                bests = [float(o.best_val) for o in opts]
                snapshots[f"{b:.2f}s"] = {
                    "target_s": float(b),
                    "actual_s": round(elapsed, 3),
                    "generations": gens,
                    "total_primal_evals": total_evals,
                    "per_start_best": bests,
                    "min_best": float(np.min(bests)),
                    "median_best": float(np.median(bests)),
                }
                recorded.add(b)
        if elapsed >= max_budget:
            break
        xs_list = [o.ask() for o in opts]
        xs_all = np.concatenate(xs_list, axis=0)
        vs_all = _eval_chunked(xs_all)
        for i, o in enumerate(opts):
            sl = slice(i * popsize, (i + 1) * popsize)
            o.tell(xs_list[i], vs_all[sl])
        total_evals += len(xs_all)
        gens += 1

    # Ensure every requested budget has a snapshot even if loop exited right at max_budget
    elapsed_end = time.perf_counter() - t0
    for b in budgets_s:
        if b not in recorded:
            bests = [float(o.best_val) for o in opts]
            snapshots[f"{b:.2f}s"] = {
                "target_s": float(b),
                "actual_s": round(elapsed_end, 3),
                "generations": gens,
                "total_primal_evals": total_evals,
                "per_start_best": bests,
                "min_best": float(np.min(bests)),
                "median_best": float(np.median(bests)),
            }

    return {
        "compile_s": round(compile_s, 3),
        "popsize_per_start": popsize,
        "total_generations": gens,
        "total_primal_evals": total_evals,
        "snapshots_ordered": [snapshots[f"{b:.2f}s"] for b in budgets_s],
    }


def run_exp_s2_cmaes_vs_gradients(
    sph_cfg: Spheroid2DConfig,
    ozik_cfg: CancerImmune2DConfig,
    building_summary: tuple[DaySummary, ...],
    *,
    browning_n_starts: int = 6,
    browning_trlm_steps: int = 45,
    ozik_n_starts: int = 8,
    ozik_adam_steps: int = 40,
    max_wall_cap_s: float = 260.0,
) -> dict[str, Any]:
    """Run Exp S2: Same-GPU CMA-ES vs Gradient TR-LM (Browning 5D) & Adam (Ozik 6D) at 1x/3x/10x."""
    t_all = time.perf_counter()
    # --- Part A: Browning Building 5D (6 identical starts) ---
    days = np.array([float(s.day) for s in building_summary], dtype=np.float64)
    t_init = float(days[0])
    total_days = float(days[-1] - t_init)
    step_idx = jnp.asarray(_day_step_indices(days, t_init, sph_cfg.dt_macro_min), dtype=jnp.int32)
    r_init = float(building_summary[0].mean_r_um)
    init_phi = float(building_summary[0].mean_phi)
    init_eta = float(building_summary[0].mean_eta)
    obs_r = jnp.asarray([s.mean_r_um for s in building_summary], dtype=jnp.float64)
    obs_phi = jnp.asarray([s.mean_phi for s in building_summary], dtype=jnp.float64)
    obs_eta = jnp.asarray([s.mean_eta for s in building_summary], dtype=jnp.float64)

    def b_res(th: Array) -> Array:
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
            [
                inv_s * (ob.r_area_um[step_idx] - obs_r) / 350.0,
                inv_s * (ob.phi[step_idx] - obs_phi),
                inv_s * (ob.eta[step_idx] - obs_eta),
                (0.14 / np.sqrt(len(days))) * (ob.r_spatial_um[step_idx] - ob.r_area_um[step_idx]) / 350.0,
            ]
        )

    def b_loss_primal(th: Array) -> Array:
        r = b_res(th)
        return jnp.sqrt(jnp.sum(r * r) + 1e-18)

    base_th = np.asarray(pack_unconstrained(default_spheroid_params()), dtype=np.float64)
    offsets = [
        np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.5, 0.4, 0.4, 0.3, 0.5]),
        np.array([1.8, 0.6, -1.6, -1.2, -1.5]),
        np.array([1.2, 0.2, -0.8, -0.5, -1.0]),
        np.array([0.8, 1.0, 0.2, 0.6, 0.8]),
        np.array([-0.2, 1.2, -0.8, 0.2, 0.4]),
    ][:browning_n_starts]
    b_starts = np.stack([base_th + d for d in offsets], axis=0)

    eye5 = jnp.eye(5, dtype=jnp.float64)

    def _rj5(th: Array) -> tuple[Array, Array]:
        pr, ta = jax.vmap(lambda e: jax.jvp(b_res, (th,), (e,)))(eye5)
        return pr[0], ta.T

    vmap_b_res = jax.jit(jax.vmap(b_res))
    vmap_b_rj = jax.jit(jax.vmap(_rj5))
    vmap_b_primal = jax.jit(jax.vmap(b_loss_primal))

    # Warm compile TR-LM
    r0_b, j0_b = vmap_b_rj(jnp.asarray(b_starts, dtype=jnp.float64))
    jax.block_until_ready((r0_b, j0_b, vmap_b_res(jnp.asarray(b_starts, dtype=jnp.float64))))

    t_b0 = time.perf_counter()
    th_np = b_starts.copy()
    r_cur = np.asarray(r0_b, dtype=np.float64).copy()
    j_cur = np.asarray(j0_b, dtype=np.float64).copy()
    cur_l = np.sqrt(np.sum(r_cur * r_cur, axis=1) + 1e-18)
    best_l = cur_l.copy()
    lams = np.full((browning_n_starts,), 1e-2, dtype=np.float64)
    for step in range(browning_trlm_steps):
        cand = np.empty_like(th_np)
        for s in range(browning_n_starts):
            js, rs = j_cur[s], r_cur[s]
            g_s = js.T @ rs
            jtj = js.T @ js
            diag = np.maximum(np.diag(jtj), 1e-3)
            try:
                delta = -np.linalg.solve(jtj + lams[s] * np.diag(diag) + 1e-4 * np.eye(5), g_s)
            except np.linalg.LinAlgError:
                delta = -0.05 * g_s / max(float(np.linalg.norm(g_s)), 1e-6)
            cand[s] = np.clip(th_np[s] + np.clip(delta, -0.8, 0.8), -7.0, 7.0)
        rc = np.asarray(vmap_b_res(jnp.asarray(cand, dtype=jnp.float64)), dtype=np.float64)
        cl = np.where(np.all(np.isfinite(rc), axis=1), np.sqrt(np.sum(rc * rc, axis=1) + 1e-18), np.inf)
        acc = cl < cur_l
        for s in range(browning_n_starts):
            if acc[s]:
                th_np[s], cur_l[s] = cand[s], cl[s]
                lams[s] = max(lams[s] / 3.0, 1e-6)
                if cl[s] < best_l[s]:
                    best_l[s] = cl[s]
            else:
                lams[s] = min(lams[s] * 3.0, 1e4)
        if np.any(acc) and step < browning_trlm_steps - 1:
            rj, jj = vmap_b_rj(jnp.asarray(th_np, dtype=jnp.float64))
            r_cur = np.asarray(rj, dtype=np.float64)
            j_cur = np.asarray(jj, dtype=jnp.float64)
    b_grad_wall_s = time.perf_counter() - t_b0

    b_budgets = (
        min(b_grad_wall_s, max_wall_cap_s / 10.0),
        min(3.0 * b_grad_wall_s, 3.0 * max_wall_cap_s / 10.0),
        min(10.0 * b_grad_wall_s, max_wall_cap_s),
    )
    b_cma = _run_batched_cmaes_timed(
        vmap_b_primal, b_starts, popsize=12, sigma0=0.8, budgets_s=b_budgets, seed_offset=100
    )
    b_cma_summary = []
    for mult, snap in zip(("1x", "3x", "10x"), b_cma["snapshots_ordered"], strict=True):
        cma_b = np.asarray(snap["per_start_best"], dtype=np.float64)
        b_cma_summary.append(
            {
                "budget_label": mult,
                **snap,
                "cma_beats_matched_grad_count": int(np.sum(cma_b < best_l)),
                "cma_beats_grad_median_count": int(np.sum(cma_b < float(np.median(best_l)))),
                "n_starts": browning_n_starts,
            }
        )

    # --- Part B: Ozik 6D Hard-Evasion + Multi-Start (8 identical starts) ---
    st_d14, statics = jax.jit(lambda: simulate_ozik_day14_checkpoint(ozik_cfg, seed=0))()
    jax.block_until_ready(st_d14)

    def o_obj_remat(th: Array) -> Array:
        _, ob = simulate_ozik_immune_phase(unpack_ozik_unconstrained(th), st_d14, ozik_cfg, statics, use_remat=True)
        return jnp.log1p(ob.live_tumour_count[-1])

    def o_obj_primal(th: Array) -> Array:
        _, ob = simulate_ozik_immune_phase(unpack_ozik_unconstrained(th), st_d14, ozik_cfg, statics, use_remat=False)
        return jnp.log1p(ob.live_tumour_count[-1])

    rng = np.random.default_rng(2019)
    o_init_list = [
        np.asarray(pack_ozik_unconstrained(hard_evasion_ozik_params()), dtype=np.float64),
        np.asarray(pack_ozik_unconstrained(default_ozik_params()), dtype=np.float64),
    ]
    for _ in range(max(ozik_n_starts - 2, 0)):
        o_init_list.append(rng.uniform(-1.5, 1.5, size=(6,)))
    o_starts = np.stack(o_init_list, axis=0)

    vmap_o_vg = jax.jit(jax.vmap(jax.value_and_grad(o_obj_remat)))
    vmap_o_primal = jax.jit(jax.vmap(o_obj_primal))
    # Warm compile
    ov0, og0 = vmap_o_vg(jnp.asarray(o_starts, dtype=jnp.float64))
    jax.block_until_ready((ov0, og0))

    sched = optax.cosine_decay_schedule(init_value=0.25, decay_steps=max(ozik_adam_steps, 1), alpha=0.05)
    opt = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(sched))
    th_o = jnp.asarray(o_starts, dtype=jnp.float64)
    opt_st = opt.init(th_o)
    o_best_log = np.asarray(ov0, dtype=np.float64).copy()

    t_o0 = time.perf_counter()
    for _ in range(ozik_adam_steps):
        vs, gs = vmap_o_vg(th_o)
        vs_np = np.asarray(vs, dtype=np.float64)
        o_best_log = np.minimum(o_best_log, vs_np)
        upd, opt_st = opt.update(gs, opt_st, th_o)
        th_o = optax.apply_updates(th_o, upd)
    vs_end = np.asarray(vmap_o_primal(th_o), dtype=np.float64)
    o_best_log = np.minimum(o_best_log, vs_end)
    o_grad_wall_s = time.perf_counter() - t_o0

    o_budgets = (
        min(o_grad_wall_s, max_wall_cap_s / 10.0),
        min(3.0 * o_grad_wall_s, 3.0 * max_wall_cap_s / 10.0),
        min(10.0 * o_grad_wall_s, max_wall_cap_s),
    )
    o_cma = _run_batched_cmaes_timed(
        vmap_o_primal, o_starts, popsize=10, sigma0=1.0, budgets_s=o_budgets, seed_offset=200
    )
    o_cma_summary = []
    for mult, snap in zip(("1x", "3x", "10x"), o_cma["snapshots_ordered"], strict=True):
        cma_log = np.asarray(snap["per_start_best"], dtype=np.float64)
        cma_live = np.expm1(cma_log)
        o_cma_summary.append(
            {
                "budget_label": mult,
                **snap,
                "per_start_best_live_tumour": [round(float(v), 4) for v in cma_live],
                "min_best_live_tumour": round(float(np.min(cma_live)), 4),
                "median_best_live_tumour": round(float(np.median(cma_live)), 4),
                "hard_evasion_start0_best_live": round(float(cma_live[0]), 4),
                "cma_beats_matched_grad_count": int(np.sum(cma_log < o_best_log)),
                "cma_beats_grad_median_count": int(np.sum(cma_log < float(np.median(o_best_log)))),
                "n_starts": ozik_n_starts,
            }
        )

    return {
        "experiment": "Exp S2: Same-GPU CMA-ES vs Gradient TR-LM / Adam at 1x, 3x, 10x Wall Time",
        "locked_splits_opened": False,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "hardware": query_hw_memory(),
        "browning_5d": {
            "n_starts": browning_n_starts,
            "gradient_trlm_wall_s": round(b_grad_wall_s, 3),
            "gradient_per_start_best_loss": [float(v) for v in best_l],
            "gradient_min_best_loss": float(np.min(best_l)),
            "gradient_median_best_loss": float(np.median(best_l)),
            "cmaes_compile_s": b_cma["compile_s"],
            "cmaes_popsize_per_start": b_cma["popsize_per_start"],
            "cmaes_checkpoints": b_cma_summary,
        },
        "ozik_6d": {
            "n_starts": ozik_n_starts,
            "gradient_adam_wall_s": round(o_grad_wall_s, 3),
            "gradient_per_start_best_log1p": [float(v) for v in o_best_log],
            "gradient_per_start_best_live_tumour": [round(float(np.expm1(v)), 4) for v in o_best_log],
            "gradient_min_best_live_tumour": round(float(np.expm1(np.min(o_best_log))), 4),
            "gradient_median_best_live_tumour": round(float(np.expm1(np.median(o_best_log))), 4),
            "gradient_hard_evasion_start0_best_live": round(float(np.expm1(o_best_log[0])), 4),
            "cmaes_compile_s": o_cma["compile_s"],
            "cmaes_popsize_per_start": o_cma["popsize_per_start"],
            "cmaes_checkpoints": o_cma_summary,
        },
    }


# =============================================================================
# Exp S3: Horizon & 16x Cell-Count Scaling Curves (Mirror of French Fig. 5)
# =============================================================================


def run_exp_s3_scaling_curves(
    *,
    horizons_days: tuple[float, ...] = (2.0, 4.0, 7.0, 14.0, 21.0, 28.0),
    n_bases: tuple[int, ...] = (18, 36, 72, 128, 256),
) -> dict[str, Any]:
    """Run Exp S3: Horizon and ~14x cell-count scaling of forward, reverse, JVP, and VRAM."""
    t0 = time.perf_counter()
    th0 = pack_unconstrained(default_spheroid_params())
    eye5 = jnp.eye(5, dtype=jnp.float64)

    def _bench_point(cfg: Spheroid2DConfig, days_h: float) -> dict[str, Any]:
        def loss_fn(th: Array, *, use_remat: bool = True) -> Array:
            _, ob = simulate_spheroid_2d(
                unpack_unconstrained(th), cfg, r_init_um=217.34, total_days=days_h, use_remat=use_remat
            )
            return jnp.mean((ob.r_area_um / 350.0) ** 2 + ob.phi**2 + ob.eta**2)

        fwd_fn = jax.jit(lambda th: loss_fn(th, use_remat=False))
        rev_fn = jax.jit(jax.value_and_grad(lambda th: loss_fn(th, use_remat=True)))
        jvp_fn = jax.jit(
            lambda th: jax.vmap(lambda e: jax.jvp(lambda t: loss_fn(t, use_remat=False), (th,), (e,)))(eye5)
        )

        tc0 = time.perf_counter()
        v0 = fwd_fn(th0)
        jax.block_until_ready(v0)
        fwd_compile_s = time.perf_counter() - tc0

        tc1 = time.perf_counter()
        rv0 = rev_fn(th0)
        jax.block_until_ready(rv0)
        rev_compile_s = time.perf_counter() - tc1

        tc2 = time.perf_counter()
        jv0 = jvp_fn(th0)
        jax.block_until_ready(jv0)
        jvp_compile_s = time.perf_counter() - tc2

        def _med(fn, reps: int = 3) -> float:
            ts = []
            for _ in range(reps):
                s = time.perf_counter()
                out = fn(th0)
                jax.block_until_ready(out)
                ts.append(time.perf_counter() - s)
            return float(np.median(ts))

        fwd_s = _med(fwd_fn)
        rev_s = _med(rev_fn)
        jvp_s = _med(jvp_fn)
        hw = query_hw_memory()
        return {
            "n_base": cfg.n_base,
            "n_max_cells": cfg.n_max,
            "horizon_days": float(days_h),
            "n_macro_steps": round(days_h * 24.0 * 60.0 / cfg.dt_macro_min),
            "fwd_compile_s": round(fwd_compile_s, 3),
            "rev_compile_s": round(rev_compile_s, 3),
            "jvp_compile_s": round(jvp_compile_s, 3),
            "fwd_s": round(fwd_s, 5),
            "rev_remat_s": round(rev_s, 5),
            "jvp_5way_s": round(jvp_s, 5),
            "rev_over_fwd": round(rev_s / max(fwd_s, 1e-9), 3),
            "jvp_over_fwd": round(jvp_s / max(fwd_s, 1e-9), 3),
            "hardware": hw,
        }

    base_cfg = Spheroid2DConfig(n_base=72)
    horizon_rows = [_bench_point(base_cfg, h) for h in horizons_days]
    cell_rows = [_bench_point(Spheroid2DConfig(n_base=nb), 14.0) for nb in n_bases]

    return {
        "experiment": "Exp S3: Horizon & Cell-Count Scaling Curves (Mirror of French Fig. 5)",
        "locked_splits_opened": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "horizon_scaling_576_cells": horizon_rows,
        "cell_count_scaling_14_days": cell_rows,
    }


# =============================================================================
# Exp F2 Training: Pure Black-Box 10-Seed Neural ODE & 10-Seed GRU-RNN Foils
# =============================================================================


def _init_neural_ode_weights(seed: int, hidden: int = 24) -> dict[str, Array]:
    rng = np.random.default_rng(seed)
    return {
        "w1": jnp.asarray(rng.normal(0.0, 0.35, size=(3, hidden)), dtype=jnp.float64),
        "b1": jnp.zeros((hidden,), dtype=jnp.float64),
        "w2": jnp.asarray(rng.normal(0.0, 0.30, size=(hidden, hidden)), dtype=jnp.float64),
        "b2": jnp.zeros((hidden,), dtype=jnp.float64),
        "w3": jnp.asarray(rng.normal(0.0, 0.05, size=(hidden, 3)), dtype=jnp.float64),
        "b3": jnp.zeros((3,), dtype=jnp.float64),
    }


def _prepare_eval_grid(
    t_init_day: float, eval_days: np.ndarray, dt_day: float
) -> tuple[int, float, np.ndarray, np.ndarray, np.ndarray]:
    """Validate ``eval_days >= t_init_day`` and compute linear interpolation weights on a uniform grid."""
    if dt_day <= 0.0 or not np.isfinite(dt_day):
        raise ValueError(f"dt_day must be finite and positive, got {dt_day}")
    if not np.isfinite(t_init_day):
        raise ValueError(f"t_init_day must be finite, got {t_init_day}")
    ev = np.asarray(eval_days, dtype=np.float64)
    if ev.ndim != 1 or ev.size == 0 or not np.all(np.isfinite(ev)):
        raise ValueError("eval_days must be a non-empty 1D finite array")
    if bool(np.any(ev < float(t_init_day) - 1e-12)):
        raise ValueError(f"eval_days contains value(s) earlier than t_init_day={t_init_day}")
    rel = np.maximum(ev - float(t_init_day), 0.0)
    total_days = float(np.max(rel))
    if total_days <= 1e-12:
        zeros_i = np.zeros((ev.size,), dtype=np.int32)
        zeros_f = np.zeros((ev.size,), dtype=np.float64)
        return 0, 0.0, zeros_i, zeros_i, zeros_f
    n_steps = max(int(np.ceil(total_days / float(dt_day))), 1)
    h = total_days / float(n_steps)
    pos = np.clip(rel / h, 0.0, float(n_steps))
    idx0 = np.clip(np.floor(pos).astype(np.int32), 0, n_steps - 1)
    idx1 = idx0 + 1
    frac = pos - idx0.astype(np.float64)
    return n_steps, h, idx0, idx1, frac


def simulate_neural_ode_trajectory(
    weights: dict[str, Array],
    r_init_um: float,
    init_phi: float,
    init_eta: float,
    t_init_day: float,
    eval_days: np.ndarray,
    *,
    dt_day: float = 0.25,
) -> tuple[Array, Array, Array]:
    """Integrate autonomous black-box Neural ODE ``dy/dt = MLP(y)`` from ``(R_0/350, phi_0, eta_0)``."""
    y0 = jnp.asarray([r_init_um / 350.0, init_phi, init_eta], dtype=jnp.float64)
    n_steps, h, idx0, idx1, frac = _prepare_eval_grid(t_init_day, eval_days, dt_day)
    if n_steps == 0:
        sel = jnp.broadcast_to(y0[None, :], (idx0.size, 3))
        return sel[:, 0] * 350.0, sel[:, 1], sel[:, 2]

    def rhs(y: Array) -> Array:
        h1 = jnp.tanh(y @ weights["w1"] + weights["b1"])
        h2 = jnp.tanh(h1 @ weights["w2"] + weights["b2"])
        return h2 @ weights["w3"] + weights["b3"]

    def rk4_step(y: Array, _u: None) -> tuple[Array, Array]:
        k1 = rhs(y)
        k2 = rhs(y + 0.5 * h * k1)
        k3 = rhs(y + 0.5 * h * k2)
        k4 = rhs(y + h * k3)
        y_n = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return y_n, y_n

    _, traj = jax.lax.scan(rk4_step, y0, None, length=n_steps)
    full = jnp.concatenate([y0[None, :], traj], axis=0)
    w_frac = jnp.asarray(frac, dtype=jnp.float64)[:, None]
    sel = (1.0 - w_frac) * full[jnp.asarray(idx0)] + w_frac * full[jnp.asarray(idx1)]
    return sel[:, 0] * 350.0, sel[:, 1], sel[:, 2]


def _init_gru_weights(seed: int, hidden: int = 16) -> dict[str, Array]:
    rng = np.random.default_rng(seed)
    in_dim = 4  # (R/350, phi, eta, dt_day/7)
    return {
        "wz": jnp.asarray(rng.normal(0.0, 0.25, size=(in_dim + hidden, hidden)), dtype=jnp.float64),
        "bz": jnp.zeros((hidden,), dtype=jnp.float64),
        "wr": jnp.asarray(rng.normal(0.0, 0.25, size=(in_dim + hidden, hidden)), dtype=jnp.float64),
        "br": jnp.zeros((hidden,), dtype=jnp.float64),
        "wh": jnp.asarray(rng.normal(0.0, 0.25, size=(in_dim + hidden, hidden)), dtype=jnp.float64),
        "bh": jnp.zeros((hidden,), dtype=jnp.float64),
        "wo": jnp.asarray(rng.normal(0.0, 0.05, size=(hidden, 3)), dtype=jnp.float64),
        "bo": jnp.zeros((3,), dtype=jnp.float64),
    }


def simulate_gru_trajectory(
    weights: dict[str, Array],
    r_init_um: float,
    init_phi: float,
    init_eta: float,
    t_init_day: float,
    eval_days: np.ndarray,
    *,
    dt_day: float = 0.5,
) -> tuple[Array, Array, Array]:
    """Roll out autoregressive black-box GRU-RNN on a uniform grid from ``(R_0, phi_0, eta_0)``."""
    y0 = jnp.asarray([r_init_um / 350.0, init_phi, init_eta], dtype=jnp.float64)
    n_steps, step_dt, idx0, idx1, frac = _prepare_eval_grid(t_init_day, eval_days, dt_day)
    if n_steps == 0:
        sel = jnp.broadcast_to(y0[None, :], (idx0.size, 3))
        return sel[:, 0] * 350.0, sel[:, 1], sel[:, 2]

    hidden = weights["bz"].shape[0]
    h0 = jnp.zeros((hidden,), dtype=jnp.float64)
    dt_feat = jnp.asarray([step_dt / 7.0], dtype=jnp.float64)

    def gru_step(carry: tuple[Array, Array], _u: None) -> tuple[tuple[Array, Array], Array]:
        y, h = carry
        x = jnp.concatenate([y, dt_feat])
        xh = jnp.concatenate([x, h])
        z = jax.nn.sigmoid(xh @ weights["wz"] + weights["bz"])
        r = jax.nn.sigmoid(xh @ weights["wr"] + weights["br"])
        xrh = jnp.concatenate([x, r * h])
        h_tilde = jnp.tanh(xrh @ weights["wh"] + weights["bh"])
        h_n = (1.0 - z) * h + z * h_tilde
        y_n = y + (h_n @ weights["wo"] + weights["bo"]) * step_dt
        return (y_n, h_n), y_n

    _, traj = jax.lax.scan(gru_step, (y0, h0), None, length=n_steps)
    full = jnp.concatenate([y0[None, :], traj], axis=0)
    w_frac = jnp.asarray(frac, dtype=jnp.float64)[:, None]
    sel = (1.0 - w_frac) * full[jnp.asarray(idx0)] + w_frac * full[jnp.asarray(idx1)]
    return sel[:, 0] * 350.0, sel[:, 1], sel[:, 2]


def fit_blackbox_foils_building(
    building_summary: tuple[DaySummary, ...],
    *,
    synth_train_summary: tuple[DaySummary, ...] | None = None,
    synth_oos_summary: tuple[DaySummary, ...] | None = None,
    n_seeds: int = 10,
    n_steps: int = 500,
    lr: float = 0.015,
    weight_decay: float = 1e-4,
) -> dict[str, Any]:
    """Train 10-seed black-box Neural ODE & 10-seed GRU-RNN strictly on Building IC=5000."""
    t0 = time.perf_counter()

    def _fit_family(family: str, summaries: tuple[DaySummary, ...]) -> tuple[list[dict[str, Array]], dict[str, Any]]:
        days = np.array([float(s.day) for s in summaries], dtype=np.float64)
        t_init = float(days[0])
        r0 = float(summaries[0].mean_r_um)
        p0 = float(summaries[0].mean_phi)
        e0 = float(summaries[0].mean_eta)
        obs_r = jnp.asarray([s.mean_r_um for s in summaries], dtype=jnp.float64)
        obs_phi = jnp.asarray([s.mean_phi for s in summaries], dtype=jnp.float64)
        obs_eta = jnp.asarray([s.mean_eta for s in summaries], dtype=jnp.float64)
        sim_fn = simulate_neural_ode_trajectory if family == "neural_ode" else simulate_gru_trajectory
        init_fn = _init_neural_ode_weights if family == "neural_ode" else _init_gru_weights

        def loss_fn(w: dict[str, Array]) -> Array:
            rh, ph, eh = sim_fn(w, r0, p0, e0, t_init, days)
            mse = (
                jnp.mean(((rh - obs_r) / 350.0) ** 2) + jnp.mean((ph - obs_phi) ** 2) + jnp.mean((eh - obs_eta) ** 2)
            ) / 3.0
            l2 = sum(jnp.sum(v * v) for v in w.values())
            return jnp.sqrt(mse + 1e-18) + weight_decay * l2

        vg = jax.jit(jax.value_and_grad(loss_fn))
        sim_jit = jax.jit(lambda w: sim_fn(w, r0, p0, e0, t_init, days))

        trained_w: list[dict[str, Array]] = []
        seed_preds_r, seed_preds_p, seed_preds_e = [], [], []
        seed_scores = []
        for s in range(n_seeds):
            w = init_fn(seed=1000 + s)
            sched = optax.cosine_decay_schedule(init_value=lr, decay_steps=max(n_steps, 1), alpha=0.05)
            opt = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(sched))
            st = opt.init(w)
            best_l = float("inf")
            best_w = w
            for _ in range(n_steps):
                lv, gw = vg(w)
                lvf = float(lv)
                if np.isfinite(lvf) and lvf < best_l:
                    best_l = lvf
                    best_w = w
                upd, st = opt.update(gw, st, w)
                w = optax.apply_updates(w, upd)
            trained_w.append(best_w)
            rh, ph, eh = sim_jit(best_w)
            rn, pn, en = (
                np.asarray(rh, dtype=np.float64),
                np.asarray(ph, dtype=np.float64),
                np.asarray(eh, dtype=np.float64),
            )
            seed_preds_r.append(rn)
            seed_preds_p.append(pn)
            seed_preds_e.append(en)
            seed_scores.append(score_unconstrained_spheroid_rmse(rn, pn, en, summaries))

        ens_r = np.mean(seed_preds_r, axis=0)
        ens_p = np.mean(seed_preds_p, axis=0)
        ens_e = np.mean(seed_preds_e, axis=0)
        ens_metrics = score_unconstrained_spheroid_rmse(ens_r, ens_p, ens_e, summaries)
        return trained_w, {
            "n_seeds": n_seeds,
            "n_weights_per_seed": int(sum(int(v.size) for v in trained_w[0].values())),
            "ensemble_mean_metrics": ens_metrics,
            "seed_composite_nrmse_median": float(np.median([x["composite_nrmse"] for x in seed_scores])),
            "seed_composite_nrmse_min": float(np.min([x["composite_nrmse"] for x in seed_scores])),
            "seed_composite_nrmse_max": float(np.max([x["composite_nrmse"] for x in seed_scores])),
            "total_seed_ordering_violations": int(sum(x["ordering_violations"] for x in seed_scores)),
        }

    ode_w, ode_build = _fit_family("neural_ode", building_summary)
    gru_w, gru_build = _fit_family("gru_rnn", building_summary)

    synth_oos_res: dict[str, Any] = {}
    if synth_train_summary is not None and synth_oos_summary is not None:
        oos_days = np.array([float(s.day) for s in synth_oos_summary], dtype=np.float64)
        oos_t0 = float(oos_days[0])
        oos_r0 = float(synth_oos_summary[0].mean_r_um)
        oos_p0 = float(synth_oos_summary[0].mean_phi)
        oos_e0 = float(synth_oos_summary[0].mean_eta)
        for fam, sim_fn in (("neural_ode", simulate_neural_ode_trajectory), ("gru_rnn", simulate_gru_trajectory)):
            tw_s, _ = _fit_family(fam, synth_train_summary)
            sim_j = jax.jit(lambda w, _fn=sim_fn: _fn(w, oos_r0, oos_p0, oos_e0, oos_t0, oos_days))
            pr, pp, pe = [], [], []
            for w in tw_s:
                rh, ph, eh = sim_j(w)
                pr.append(np.asarray(rh, dtype=np.float64))
                pp.append(np.asarray(ph, dtype=np.float64))
                pe.append(np.asarray(eh, dtype=np.float64))
            synth_oos_res[fam] = score_unconstrained_spheroid_rmse(
                np.mean(pr, axis=0), np.mean(pp, axis=0), np.mean(pe, axis=0), synth_oos_summary
            )

    return {
        "experiment": "Exp F2 Pre-Freeze Training: 10-Seed Black-Box Neural ODE & GRU-RNN on Building IC=5000",
        "locked_splits_opened": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "building": {
            "neural_ode_10seed": ode_build,
            "gru_rnn_10seed": gru_build,
        },
        "synthetic_outside_menu_oos": synth_oos_res,
        "frozen_weights": {
            "neural_ode_10seed": [{k: np.asarray(v, dtype=np.float64).tolist() for k, v in w.items()} for w in ode_w],
            "gru_rnn_10seed": [{k: np.asarray(v, dtype=np.float64).tolist() for k, v in w.items()} for w in gru_w],
        },
    }
