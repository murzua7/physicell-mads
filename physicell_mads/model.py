"""Canonical mads-jax Model implementation of 2D PhysiCell Cancer-Immune MADS.

Binds all 6 PhysiCell mechanisms against ``physicell_mads.ontology.build_physicell_2d_ontology``
using strictly named ``mads_jax.smooth`` stand-ins (zero unnamed discrete switches) so
``mads_jax.audit.audit(model)`` satisfies all six MADS criteria (C0..C5).
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import mads_jax.smooth as S
import numpy as np
from mads_jax.model import BuiltModel, Model
from mads_jax.ontology import Institution, Ontology

from physicell_mads.constants import CANCER_IMMUNE_2D_DEFAULTS, PHYSICELL_BIOPHYSICS


def _ration_fill_ratio(site: str, total: jax.Array, supply: jax.Array, tau: jax.Array) -> jax.Array:
    """Smooth proportional fill rate min(1, supply / total) with removable-singularity limit 1 at total == 0."""
    safe_tot = S.guard(f"{site}_tot", total, "zero demand approaches unit fill rate", fill=1e-100)
    return S.ration(site, jnp.ones_like(total)[:, None], supply / safe_tot, tau)[:, 0]


def build_physicell_2d_model(onto: Ontology, *, dt_min: float = 6.0) -> BuiltModel:
    """Build the verified mads-jax 2D PhysiCell Cancer-Immune model against ``onto``."""
    bp = PHYSICELL_BIOPHYSICS
    ci = CANCER_IMMUNE_2D_DEFAULTS
    m = Model(onto)

    # Tier-3 trainable parameters (C5: strictly Tier-3 parameters train; temperatures fixed)
    m.param("o2_diffusion_scale", 0.05, "unit", mechanism="microenvironment_transport")
    m.param("chem_diffusion_scale", 0.04, "unit", mechanism="microenvironment_transport")
    m.param("o2_uptake_rate", bp.o2_cancer_uptake_per_min, "positive", mechanism="cellular_uptake_secretion")
    m.param("chem_secrete_rate", ci.chemokine_secretion_rate_per_min, "positive", mechanism="cellular_uptake_secretion")
    m.param("prolif_rate", bp.live_division_rate_per_min, "positive", mechanism="tumour_o2_phenotype")
    m.param("necrosis_max_rate", bp.max_necrosis_rate_per_min, "positive", mechanism="tumour_o2_phenotype")
    m.param("bg_apoptosis_rate", bp.cancer_apoptosis_rate_pc4_per_min, "positive", mechanism="tumour_o2_phenotype")
    m.param("repulsion_strength", bp.cell_cell_repulsion_strength_um_per_min, "positive", mechanism="cell_mechanics_2d")
    m.param("adhesion_strength", bp.cell_cell_adhesion_strength_um_per_min, "positive", mechanism="cell_mechanics_2d")
    # Ozik (2019) Table 2 exact 6D immune control parameters (d1..d6)
    m.param(
        "immune_apoptosis_rate",
        ci.immune_apoptosis_rate_default_per_min,
        "positive",
        mechanism="immune_chemotaxis_docking",
    )
    m.param("oncoprotein_threshold", ci.oncoprotein_threshold_default, "unit", mechanism="immune_tumour_killing")
    m.param("immune_kill_rate", ci.immune_kill_rate_default_per_min, "positive", mechanism="immune_tumour_killing")
    m.param(
        "immune_attachment_rate",
        ci.immune_attachment_rate_default_per_min,
        "positive",
        mechanism="immune_chemotaxis_docking",
    )
    m.param(
        "immune_attachment_lifetime",
        ci.immune_attachment_lifetime_default_min,
        "positive",
        mechanism="immune_chemotaxis_docking",
    )
    m.param("immune_migration_bias", ci.immune_migration_bias_default, "unit", mechanism="immune_chemotaxis_docking")

    # Fixed smoothing temperatures (non-trainable so C5 stays ●)
    m.param("tau_o2", 0.5, "positive", temperature=True)
    m.param("tau_onco", 0.1, "positive", temperature=True)
    m.param("tau_stock", 1e-4, "positive", temperature=True)

    dt = float(dt_min)
    voxel_vol = float(bp.voxel_volume_um3)
    cell_vol = float(bp.cell_volume_total_um3)

    # 1. Microenvironment transport: exact zero-sum edge diffusion + decay + boundary bath + gradients
    @m.implements(
        "microenvironment_transport",
        reads=(
            "voxels.o2_mass",
            "voxels.chem_mass",
            "voxels.x_center",
            "voxels.y_center",
            "voxels.is_dirichlet",
            "rel.voxel_diffusion",
            "institution.o2_decay_rate",
            "institution.o2_boundary_physioxia",
            "institution.chemokine_decay_rate",
        ),
    )
    def transport(q: Any, p: Any) -> dict[str, jax.Array]:
        edges = q.rel.voxel_diffusion
        o2_diff = edges.at_src(q.voxels.o2_mass) - edges.at_dst(q.voxels.o2_mass)
        chem_diff = edges.at_src(q.voxels.chem_mass) - edges.at_dst(q.voxels.chem_mass)

        # Natural decay + Dirichlet bath relaxation on outer voxels (reconciled to reservoir).
        # Reserve post-decay/BC stock before rationing diffusive outflow so o2_mass and chem_mass stay >= 0 for all dt.
        o2_target_mass = q.institution.o2_boundary_physioxia * voxel_vol
        o2_surv = jnp.exp(-q.institution.o2_decay_rate * dt)
        o2_decay = (1.0 - o2_surv) * q.voxels.o2_mass
        o2_bc_restore = q.voxels.is_dirichlet * (q.voxels.o2_mass - o2_target_mass)
        o2_net_out = (1.0 - q.voxels.is_dirichlet) * o2_decay + o2_bc_restore
        o2_post_bc = (1.0 - q.voxels.is_dirichlet) * o2_surv * q.voxels.o2_mass + q.voxels.is_dirichlet * o2_target_mass

        chem_surv = jnp.exp(-q.institution.chemokine_decay_rate * dt)
        chem_decay = (1.0 - chem_surv) * q.voxels.chem_mass
        chem_post_decay = chem_surv * q.voxels.chem_mass

        # Conservative positive-only outflow rationed against post-decay/BC stock so densities stay >= 0
        o2_out_raw = p.o2_diffusion_scale * S.relu("o2_diff_pos", o2_diff, p.tau_stock)
        o2_out_tot = edges.flow_out(o2_out_raw)
        o2_scale = _ration_fill_ratio("o2_diff_cap", o2_out_tot, 0.5 * o2_post_bc, p.tau_stock)
        o2_flux = o2_out_raw * edges.at_src(o2_scale)

        chem_out_raw = p.chem_diffusion_scale * S.relu("chem_diff_pos", chem_diff, p.tau_stock)
        chem_out_tot = edges.flow_out(chem_out_raw)
        chem_scale = _ration_fill_ratio("chem_diff_cap", chem_out_tot, 0.5 * chem_post_decay, p.tau_stock)
        chem_flux = chem_out_raw * edges.at_src(chem_scale)

        # Spatial chemokine gradient along directed neighbor edges (exact 2nd-order interior & 1st-order boundary)
        d_x = edges.at_dst(q.voxels.x_center) - edges.at_src(q.voxels.x_center)
        d_y = edges.at_dst(q.voxels.y_center) - edges.at_src(q.voxels.y_center)
        d_c = (edges.at_dst(q.voxels.chem_mass) - edges.at_src(q.voxels.chem_mass)) / voxel_vol
        dx2_sum = edges.flow_out(d_x * d_x)
        dy2_sum = edges.flow_out(d_y * d_y)
        grad_x = edges.flow_out(d_c * d_x) / S.guard("chem_grad_dx2", dx2_sum, "axis-free voxel has zero x-gradient")
        grad_y = edges.flow_out(d_c * d_y) / S.guard("chem_grad_dy2", dy2_sum, "axis-free voxel has zero y-gradient")

        return {
            "o2_diffuse": o2_flux,
            "chem_diffuse": chem_flux,
            "o2_decay_and_bc": o2_net_out,
            "chem_decay": chem_decay,
            "voxels.chem_grad_x": grad_x,
            "voxels.chem_grad_y": grad_y,
        }

    # 2. Cellular oxygen uptake & chemokine secretion (exact double-entry with voxels)
    @m.implements(
        "cellular_uptake_secretion",
        reads=(
            "voxels.o2_mass",
            "voxels.chem_mass",
            "tumour_cells.live_prolif",
            "tumour_cells.live_quiescent",
            "tumour_cells.apoptotic",
            "tumour_cells.necrotic",
            "immune_cells.alive_free",
            "immune_cells.alive_docked",
            "rel.tumour_voxel_link",
            "rel.immune_voxel_link",
        ),
    )
    def uptake_secrete(q: Any, p: Any) -> dict[str, jax.Array]:
        edges = q.rel.tumour_voxel_link
        imm_edges = q.rel.immune_voxel_link
        # Local oxygen concentration [mmHg] sampled by each tumour and immune cell
        vox_o2_conc = q.voxels.o2_mass / voxel_vol
        link_w_sum = S.guard("tumour_vox_w", edges.out_strength(), "every cell links to >= 1 voxel")
        local_o2 = edges.flow_out(edges.weight * edges.at_dst(vox_o2_conc)) / link_w_sum
        imm_w_sum = S.guard("immune_vox_w", imm_edges.out_strength(), "every immune cell links to >= 1 voxel")
        imm_o2 = imm_edges.flow_out(imm_edges.weight * imm_edges.at_dst(vox_o2_conc)) / imm_w_sum

        # Live cells uptake at 1.0x, dead cells at 0.10x (PhysiCell_cell.cpp:377)
        live_t = q.tumour_cells.live_prolif + q.tumour_cells.live_quiescent
        dead_t = q.tumour_cells.apoptotic + q.tumour_cells.necrotic
        eff_uptake_weight = live_t + 0.10 * dead_t
        alpha = (dt * cell_vol) / voxel_vol

        # Immune cells uptake oxygen at 0.1x cancer rate (cancer_immune_2D.cpp:90-91)
        live_imm = q.immune_cells.alive_free + q.immune_cells.alive_docked
        edge_want_t = (
            edges.weight
            * edges.at_src(eff_uptake_weight)
            * (1.0 - jnp.exp(-alpha * p.o2_uptake_rate))
            * edges.at_dst(q.voxels.o2_mass)
        )
        edge_want_i = (
            imm_edges.weight
            * imm_edges.at_src(live_imm)
            * (1.0 - jnp.exp(-alpha * float(bp.o2_immune_relative_uptake) * p.o2_uptake_rate))
            * imm_edges.at_dst(q.voxels.o2_mass)
        )
        vox_want = edges.flow_in(edge_want_t) + imm_edges.flow_in(edge_want_i)
        fill_ratio = _ration_fill_ratio("o2_uptake_cap", vox_want, 0.9 * q.voxels.o2_mass, p.tau_stock)
        o2_uptake_t = edge_want_t * edges.at_dst(fill_ratio)
        o2_uptake_i = edge_want_i * imm_edges.at_dst(fill_ratio)

        # Chemokine secretion by live + dead tumour cells toward saturation density = 1.0
        # (cancer_immune_2D.cpp:528,537: dead tumour cells still secrete at 10/min until cleared)
        all_present = live_t + dead_t
        chem_deficit = S.relu("chem_deficit", voxel_vol - q.voxels.chem_mass, p.tau_stock)
        chem_sec_raw = (
            edges.weight
            * edges.at_src(all_present)
            * (1.0 - jnp.exp(-alpha * p.chem_secrete_rate))
            * edges.at_dst(chem_deficit)
        )
        vox_sec_tot = edges.flow_in(chem_sec_raw)
        sec_ratio = _ration_fill_ratio("chem_sat_cap", vox_sec_tot, chem_deficit, p.tau_stock)
        chem_sec_flow = chem_sec_raw * edges.at_dst(sec_ratio)

        return {
            "tumour_o2_uptake": o2_uptake_t,
            "immune_o2_uptake": o2_uptake_i,
            "tumour_chem_secrete": chem_sec_flow,
            "tumour_cells.local_o2": local_o2,
            "immune_cells.local_o2": imm_o2,
        }

    # 3. Tumour oxygen- and oncoprotein-dependent phenotype transitions (smooth stand-ins, C0)
    @m.implements(
        "tumour_o2_phenotype",
        reads=(
            "tumour_cells.live_prolif",
            "tumour_cells.live_quiescent",
            "tumour_cells.apoptotic",
            "tumour_cells.necrotic",
            "tumour_cells.birth_pool",
            "tumour_cells.local_o2",
            "tumour_cells.oncoprotein",
            "institution.o2_prolif_threshold",
            "institution.o2_necrosis_threshold",
            "institution.o2_boundary_physioxia",
            "institution.mcf7_cell_radius",
            "institution.apoptosis_duration_const",
        ),
    )
    def tumour_phenotype(q: Any, p: Any) -> dict[str, jax.Array]:
        po2 = q.tumour_cells.local_o2
        o2_thresh = q.institution.o2_prolif_threshold
        o2_sat = q.institution.o2_boundary_physioxia
        o2_nec = q.institution.o2_necrosis_threshold

        # Smooth PhysiCell proliferation & necrosis multipliers (standard_models.cpp:875-900)
        o2_span = S.guard("o2_span", o2_sat - o2_thresh, "positive span")
        m_prolif = S.clip(
            "o2_prolif_ramp",
            (po2 - o2_thresh) / o2_span,
            0.0,
            1.0,
            p.tau_o2 / o2_span,
        )
        m_nec = S.clip("o2_nec_ramp", (o2_nec - po2) / 2.5, 0.0, 1.0, p.tau_o2 / 2.5)

        # Mitosis draws strictly from birth_pool so total tumour lineage stays exact Tier 0
        r_div = q.tumour_cells.oncoprotein * p.prolif_rate * m_prolif
        wanted_birth = (1.0 - jnp.exp(-r_div * dt)) * q.tumour_cells.live_prolif
        mitosis = S.ration("mitosis_pool_cap", wanted_birth[:, None], q.tumour_cells.birth_pool, p.tau_stock)[:, 0]

        # Competing hazards out of live_prolif: hypoxic arrest vs background apoptosis
        h_arrest = (1.0 - m_prolif) * (1.0 / 60.0)
        h_apop = p.bg_apoptosis_rate
        h_tot = h_arrest + h_apop
        exit_prob = 1.0 - jnp.exp(-h_tot * dt)
        h_safe = S.guard("prolif_hazard", h_tot, "zero hazard gives zero exit")
        arrest_flow = q.tumour_cells.live_prolif * exit_prob * (h_arrest / h_safe)
        bg_apop_flow = q.tumour_cells.live_prolif * exit_prob * (h_apop / h_safe)

        # Quiescent -> Necrotic under hypoxia below 5 mmHg
        r_nec = p.necrosis_max_rate * m_nec
        nec_flow = (1.0 - jnp.exp(-r_nec * dt)) * q.tumour_cells.live_quiescent

        # Apoptosis & necrosis clearance (516 min and 86400 min, PhysiCell_standard_models.cpp:445,487)
        apop_clear = (1.0 - jnp.exp(-dt / q.institution.apoptosis_duration_const)) * q.tumour_cells.apoptotic
        nec_clear = (1.0 - jnp.exp(-dt / float(bp.necrosis_lysed_duration_min))) * q.tumour_cells.necrotic

        # Effective cell radius scaled smoothly by present cell mass (guard against V -> 0)
        present = (
            q.tumour_cells.live_prolif
            + q.tumour_cells.live_quiescent
            + q.tumour_cells.apoptotic
            + q.tumour_cells.necrotic
        )
        radius = q.institution.mcf7_cell_radius * jnp.power(
            S.relu("present_vol_floor", present, p.tau_stock) + 1e-6, 1.0 / 3.0
        )
        return {
            "tumour_mitosis": mitosis,
            "tumour_arrest": arrest_flow,
            "tumour_bg_apoptosis": bg_apop_flow,
            "tumour_necrosis_from_q": nec_flow,
            "tumour_apop_clear": apop_clear,
            "tumour_nec_clear": nec_clear,
            "tumour_cells.radius": radius,
        }

    # 4. 2D pairwise repulsion-adhesion tumour mechanics (safe-sqrt regularized)
    @m.implements(
        "cell_mechanics_2d",
        reads=(
            "tumour_cells.pos_x",
            "tumour_cells.pos_y",
            "tumour_cells.vel_x",
            "tumour_cells.vel_y",
            "tumour_cells.radius",
            "tumour_cells.live_prolif",
            "tumour_cells.live_quiescent",
            "tumour_cells.necrotic",
        ),
        previous_step=(
            "tumour_cells.pos_x",
            "tumour_cells.pos_y",
            "tumour_cells.vel_x",
            "tumour_cells.vel_y",
        ),
    )
    def mechanics_2d(q: Any, p: Any) -> dict[str, jax.Array]:
        px = q.tumour_cells.pos_x
        py = q.tumour_cells.pos_y
        rad = q.tumour_cells.radius
        alive = q.tumour_cells.live_prolif + q.tumour_cells.live_quiescent + q.tumour_cells.necrotic
        n = px.shape[0]
        dx_m = px[:, None] - px[None, :]
        dy_m = py[:, None] - py[None, :]
        d2 = dx_m * dx_m + dy_m * dy_m
        off_diag = 1.0 - jnp.eye(n, dtype=px.dtype)
        # Safe sqrt with eps = 1e-4 um guarantees strictly finite reverse-mode gradients
        r = jnp.sqrt(d2 + 1e-8 + (1.0 - off_diag))
        r_sum = rad[:, None] + rad[None, :]
        r_adh = float(bp.relative_maximum_adhesion_distance) * r_sum

        rep = S.relu("mech_rep", 1.0 - r / S.guard("r_sum", r_sum, "positive radii"), p.tau_stock)
        adh = S.relu("mech_adh", 1.0 - r / S.guard("r_adh", r_adh, "positive adhesion cutoff"), p.tau_stock)
        f_net = (p.repulsion_strength * rep * rep - p.adhesion_strength * adh * adh) * off_diag
        pw = alive[:, None] * alive[None, :]
        scale = pw * f_net / r
        vx = jnp.sum(scale * dx_m, axis=1)
        vy = jnp.sum(scale * dy_m, axis=1)

        # Damped Adams-Bashforth step using mechanics_dt sub-scale (0.1 min)
        mech_dt = float(bp.mechanics_dt_min)
        next_x = px + 1.5 * mech_dt * vx - 0.5 * mech_dt * q.tumour_cells.vel_x
        next_y = py + 1.5 * mech_dt * vy - 0.5 * mech_dt * q.tumour_cells.vel_y
        return {
            "tumour_cells.pos_x": next_x,
            "tumour_cells.pos_y": next_y,
            "tumour_cells.vel_x": vx,
            "tumour_cells.vel_y": vy,
        }

    # 5. Immune chemotaxis, docking, detachment, and apoptosis (reads published obs -> C3 ●)
    @m.implements(
        "immune_chemotaxis_docking",
        reads=(
            "immune_cells.alive_free",
            "immune_cells.alive_docked",
            "immune_cells.apoptotic",
            "immune_cells.pos_x",
            "immune_cells.pos_y",
            "immune_cells.vel_x",
            "immune_cells.vel_y",
            "immune_cells.mot_x",
            "immune_cells.mot_y",
            "voxels.chem_grad_x",
            "voxels.chem_grad_y",
            "tumour_cells.pos_x",
            "tumour_cells.pos_y",
            "tumour_cells.live_prolif",
            "tumour_cells.live_quiescent",
            "rel.immune_tumour_contact",
            "rel.immune_voxel_link",
            "obs.live_tumour_total",
            "institution.apoptosis_duration_const",
        ),
        previous_step=(
            "immune_cells.pos_x",
            "immune_cells.pos_y",
            "immune_cells.vel_x",
            "immune_cells.vel_y",
            "immune_cells.mot_x",
            "immune_cells.mot_y",
        ),
    )
    def immune_chemotaxis(q: Any, p: Any) -> dict[str, jax.Array]:
        # Local chemokine gradient sampled via immune_voxel_link + candidate tumour pull
        edges = q.rel.immune_tumour_contact
        iv_edges = q.rel.immune_voxel_link
        iv_w = S.guard("imm_vox_grad_w", iv_edges.out_strength(), "every immune cell links to >= 1 voxel")
        gx_local = iv_edges.flow_out(iv_edges.weight * iv_edges.at_dst(q.voxels.chem_grad_x)) / iv_w
        gy_local = iv_edges.flow_out(iv_edges.weight * iv_edges.at_dst(q.voxels.chem_grad_y)) / iv_w
        tx_mean = edges.flow_out(edges.weight * edges.at_dst(q.tumour_cells.pos_x)) / S.guard(
            "imm_link_w", edges.out_strength(), "every immune cell has candidate tumour links"
        )
        ty_mean = edges.flow_out(edges.weight * edges.at_dst(q.tumour_cells.pos_y)) / S.guard(
            "imm_link_wy", edges.out_strength(), "every immune cell has candidate tumour links"
        )
        dir_x = gx_local + 1e-3 * (tx_mean - q.immune_cells.pos_x)
        dir_y = gy_local + 1e-3 * (ty_mean - q.immune_cells.pos_y)
        norm = jnp.sqrt(dir_x * dir_x + dir_y * dir_y + 1e-8)

        # Agent-aggregate feedback (C3): immune activation gated smoothly on live_tumour_total > 0
        tumour_present = S.step("immune_tumour_gate", q.obs.live_tumour_total, 1e-3, p.tau_stock)
        speed = float(ci.immune_migration_speed_um_per_min) * tumour_present
        target_mx = speed * p.immune_migration_bias * (dir_x / norm)
        target_my = speed * p.immune_migration_bias * (dir_y / norm)
        # Smooth exponential persistence relaxation replacing discontinuous Bernoulli tumble
        alpha_p = 1.0 - jnp.exp(-dt / float(ci.immune_persistence_time_min))
        mot_x = (1.0 - alpha_p) * q.immune_cells.mot_x + alpha_p * target_mx
        mot_y = (1.0 - alpha_p) * q.immune_cells.mot_y + alpha_p * target_my

        mech_dt = float(bp.mechanics_dt_min)
        vx = mot_x * q.immune_cells.alive_free
        vy = mot_y * q.immune_cells.alive_free
        nx_pos = q.immune_cells.pos_x + 1.5 * mech_dt * vx - 0.5 * mech_dt * q.immune_cells.vel_x
        ny_pos = q.immune_cells.pos_y + 1.5 * mech_dt * vy - 0.5 * mech_dt * q.immune_cells.vel_y

        # Smooth docking vs detachment balance (Ozik 2019 d4=attachment_rate, d5=attachment_lifetime)
        nearby_live = edges.flow_out(
            edges.weight * edges.at_dst(q.tumour_cells.live_prolif + q.tumour_cells.live_quiescent)
        )
        prox = S.step("immune_dock_prox", nearby_live, 1e-3, p.tau_stock)
        r_attach = p.immune_attachment_rate * prox
        r_detach = 1.0 / S.guard("att_life", p.immune_attachment_lifetime, "positive lifetime")
        r_apop = p.immune_apoptosis_rate

        # Competing hazards out of alive_free: docking vs immune apoptosis
        h_free = r_attach + r_apop
        p_free = 1.0 - jnp.exp(-h_free * dt)
        h_safe = S.guard("imm_free_h", h_free, "zero hazard")
        dock_in = q.immune_cells.alive_free * p_free * (r_attach / h_safe)
        apop_in = q.immune_cells.alive_free * p_free * (r_apop / h_safe)
        detach_out = q.immune_cells.alive_docked * (1.0 - jnp.exp(-r_detach * dt))
        net_dock = dock_in - detach_out
        imm_clear = (
            1.0 - jnp.exp(-dt / q.institution.apoptosis_duration_const)
        ) * q.immune_cells.apoptotic

        return {
            "immune_dock_flow": net_dock,
            "immune_apoptosis_flow": apop_in,
            "immune_apop_clear": imm_clear,
            "immune_cells.pos_x": nx_pos,
            "immune_cells.pos_y": ny_pos,
            "immune_cells.vel_x": vx,
            "immune_cells.vel_y": vy,
            "immune_cells.mot_x": mot_x,
            "immune_cells.mot_y": mot_y,
        }

    # 6. Contact-mediated immune apoptosis induction (Ozik 2019 d2=p_threshold, d3=r_kill)
    @m.implements(
        "immune_tumour_killing",
        reads=(
            "immune_cells.alive_docked",
            "tumour_cells.live_prolif",
            "tumour_cells.live_quiescent",
            "tumour_cells.oncoprotein",
            "rel.immune_tumour_contact",
        ),
    )
    def immune_kill(q: Any, p: Any) -> dict[str, jax.Array]:
        edges = q.rel.immune_tumour_contact
        p_onco = edges.at_dst(q.tumour_cells.oncoprotein)
        denom = S.guard("onco_span", float(ci.oncoprotein_saturation) - p.oncoprotein_threshold, "p_sat > p_th")
        # Smooth PhysiCell oncoprotein scale (cancer_immune_2D.cpp:743-766)
        scale = S.clip("onco_scale", (p_onco - p.oncoprotein_threshold) / denom, 0.0, 1.0, p.tau_onco)
        edge_kill_rate = edges.weight * edges.at_src(q.immune_cells.alive_docked) * p.immune_kill_rate * scale
        kill_frac = 1.0 - jnp.exp(-edge_kill_rate * dt)

        want_p = kill_frac * edges.at_dst(q.tumour_cells.live_prolif)
        want_q = kill_frac * edges.at_dst(q.tumour_cells.live_quiescent)

        # Ration per-tumour-cell kill across all attacking immune edges so live stocks stay >= 0
        tot_p = edges.flow_in(want_p)
        kill_p = want_p * edges.at_dst(
            _ration_fill_ratio("kill_prolif_cap", tot_p, q.tumour_cells.live_prolif, p.tau_stock)
        )

        tot_q = edges.flow_in(want_q)
        kill_q = want_q * edges.at_dst(
            _ration_fill_ratio("kill_quiesc_cap", tot_q, q.tumour_cells.live_quiescent, p.tau_stock)
        )
        return {"immune_kill_prolif": kill_p, "immune_kill_quiescent": kill_q}

    # Observations matching Browning (2021) linear radius ratios & Ozik (2019) tumour burden
    m.observe(
        "live_tumour_total",
        lambda q: jnp.sum(q.tumour_cells.live_prolif + q.tumour_cells.live_quiescent),
    )

    def _outer_radius(q: Any) -> jax.Array:
        w = (
            q.tumour_cells.live_prolif
            + q.tumour_cells.live_quiescent
            + q.tumour_cells.apoptotic
            + q.tumour_cells.necrotic
        )
        r2 = q.tumour_cells.pos_x**2 + q.tumour_cells.pos_y**2
        # Equivalent 2D disc radius from area-weighted second moment: for uniform disc, E[r^2] = R^2 / 2
        w_sum = jnp.sum(w) + 1e-12
        return jnp.sqrt(2.0 * jnp.sum(w * r2) / w_sum + 1e-8)

    def _phi_ratio(q: Any) -> jax.Array:
        prolif = jnp.sum(q.tumour_cells.live_prolif)
        inhib = jnp.sum(q.tumour_cells.live_quiescent + q.tumour_cells.necrotic)
        tot = prolif + inhib + 1e-12
        # Algebraic non-negative 2D radius map (no nested jnp.maximum 0.25x subgradient tie at 0)
        return jnp.sqrt(inhib / tot + 1e-8) - 1e-4

    def _eta_ratio(q: Any) -> jax.Array:
        prolif = jnp.sum(q.tumour_cells.live_prolif)
        quiesc = jnp.sum(q.tumour_cells.live_quiescent)
        nec = jnp.sum(q.tumour_cells.necrotic)
        tot = prolif + quiesc + nec + 1e-12
        return jnp.sqrt(nec / tot + 1e-8) - 1e-4

    m.observe("tumour_outer_radius", _outer_radius)
    m.observe("inhibited_radius_ratio", _phi_ratio)
    m.observe("necrotic_radius_ratio", _eta_ratio)
    return m.build()


def make_2d_opening(
    model: BuiltModel,
    *,
    nx: int = 15,
    ny: int = 15,
    domain_half_um: float = 300.0,
    initial_tumour_radius_um: float = 120.0,
    seed: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct a physically consistent 2D opening state and relation wiring for ``model``."""
    bp = PHYSICELL_BIOPHYSICS
    ci = CANCER_IMMUNE_2D_DEFAULTS
    rng = np.random.default_rng(seed)

    caps = model.layout.capacities
    n_vox = caps["voxels"]
    n_tum = caps["tumour_cells"]
    n_imm = caps["immune_cells"]
    if n_vox != nx * ny:
        raise ValueError(f"Voxel capacity {n_vox} does not match nx*ny={nx * ny}")

    state, statics = model.zeros()

    # 1. 2D BioFVM voxel coordinates & outer Dirichlet indicators
    xs = np.linspace(-domain_half_um, domain_half_um, nx, dtype=np.float64)
    ys = np.linspace(-domain_half_um, domain_half_um, ny, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    is_dir = np.zeros((nx, ny), dtype=np.float64)
    is_dir[0, :] = 1.0
    is_dir[-1, :] = 1.0
    is_dir[:, 0] = 1.0
    is_dir[:, -1] = 1.0

    statics["agents"]["voxels"]["x_center"] = jnp.asarray(gx.ravel())
    statics["agents"]["voxels"]["y_center"] = jnp.asarray(gy.ravel())
    statics["agents"]["voxels"]["is_dirichlet"] = jnp.asarray(is_dir.ravel())
    state["agents"]["voxels"]["o2_mass"] = jnp.full((n_vox,), bp.o2_boundary_mmhg * bp.voxel_volume_um3)
    state["agents"]["voxels"]["o2_reservoir"] = jnp.zeros((n_vox,))
    state["agents"]["voxels"]["chem_mass"] = jnp.zeros((n_vox,))
    state["agents"]["voxels"]["chem_reservoir"] = jnp.zeros((n_vox,))

    # 2. Tumour cells arranged inside 2D disc of radius initial_tumour_radius_um
    angles = np.linspace(0.0, 2.0 * np.pi, n_tum, endpoint=False)
    radii = initial_tumour_radius_um * np.sqrt((np.arange(n_tum) + 0.5) / n_tum)
    tx = radii * np.cos(angles)
    ty = radii * np.sin(angles)
    onco = np.maximum(0.0, rng.normal(ci.oncoprotein_mean, ci.oncoprotein_sd, size=n_tum))

    state["agents"]["tumour_cells"]["live_prolif"] = jnp.ones((n_tum,))
    state["agents"]["tumour_cells"]["live_quiescent"] = jnp.zeros((n_tum,))
    state["agents"]["tumour_cells"]["apoptotic"] = jnp.zeros((n_tum,))
    state["agents"]["tumour_cells"]["necrotic"] = jnp.zeros((n_tum,))
    state["agents"]["tumour_cells"]["cleared"] = jnp.zeros((n_tum,))
    state["agents"]["tumour_cells"]["birth_pool"] = jnp.full((n_tum,), 4.0)
    state["agents"]["tumour_cells"]["o2_taken"] = jnp.zeros((n_tum,))
    state["agents"]["tumour_cells"]["pos_x"] = jnp.asarray(tx)
    state["agents"]["tumour_cells"]["pos_y"] = jnp.asarray(ty)
    state["agents"]["tumour_cells"]["radius"] = jnp.full((n_tum,), bp.cell_radius_um)
    state["agents"]["tumour_cells"]["local_o2"] = jnp.full((n_tum,), bp.o2_boundary_mmhg)
    statics["agents"]["tumour_cells"]["oncoprotein"] = jnp.asarray(onco)

    # 3. Immune cells arranged in annular ring (R_tumor + 30 .. R_tumor + 105 um)
    imm_angles = np.linspace(0.0, 2.0 * np.pi, n_imm, endpoint=False)
    imm_r = initial_tumour_radius_um + ci.immune_seeding_min_dist_um + 0.5 * ci.immune_seeding_thickness_um
    ix = imm_r * np.cos(imm_angles)
    iy = imm_r * np.sin(imm_angles)

    state["agents"]["immune_cells"]["alive_free"] = jnp.ones((n_imm,))
    state["agents"]["immune_cells"]["alive_docked"] = jnp.zeros((n_imm,))
    state["agents"]["immune_cells"]["apoptotic"] = jnp.zeros((n_imm,))
    state["agents"]["immune_cells"]["cleared"] = jnp.zeros((n_imm,))
    state["agents"]["immune_cells"]["o2_taken"] = jnp.zeros((n_imm,))
    state["agents"]["immune_cells"]["pos_x"] = jnp.asarray(ix)
    state["agents"]["immune_cells"]["pos_y"] = jnp.asarray(iy)
    state["agents"]["immune_cells"]["local_o2"] = jnp.full((n_imm,), bp.o2_boundary_mmhg)

    # 4. Wire stored relations
    def wire(name: str, src: np.ndarray, dst: np.ndarray, w: np.ndarray) -> None:
        cap = caps[name]
        s = np.zeros(cap, dtype=np.int32)
        d = np.zeros(cap, dtype=np.int32)
        a = np.zeros(cap, dtype=np.float64)
        wt = np.zeros(cap, dtype=np.float64)
        k = len(src)
        s[:k], d[:k], a[:k], wt[:k] = src, dst, 1.0, w
        statics["relations"][name]["src"] = jnp.asarray(s)
        statics["relations"][name]["dst"] = jnp.asarray(d)
        state["relations"][name]["active"] = jnp.asarray(a)
        state["relations"][name]["weight"] = jnp.asarray(wt)

    # 4a. 2D 4-neighbor directed diffusion stencil
    d_src, d_dst = [], []
    for i in range(nx):
        for j in range(ny):
            u = i * ny + j
            if i + 1 < nx:
                v = (i + 1) * ny + j
                d_src.extend([u, v])
                d_dst.extend([v, u])
            if j + 1 < ny:
                v = i * ny + (j + 1)
                d_src.extend([u, v])
                d_dst.extend([v, u])
    wire("voxel_diffusion", np.array(d_src), np.array(d_dst), np.ones(len(d_src), dtype=np.float64))

    # 4b. Tumour-to-nearest-4-voxels coupling
    vox_xy = np.stack([gx.ravel(), gy.ravel()], axis=-1)
    tum_xy = np.stack([tx, ty], axis=-1)
    tv_src, tv_dst, tv_w = [], [], []
    for ti in range(n_tum):
        dists = np.sum((vox_xy - tum_xy[ti]) ** 2, axis=-1)
        nearest4 = np.argsort(dists)[:4]
        inv = 1.0 / (np.sqrt(dists[nearest4]) + 1.0)
        inv /= inv.sum()
        for v_idx, weight in zip(nearest4, inv, strict=True):
            tv_src.append(ti)
            tv_dst.append(int(v_idx))
            tv_w.append(float(weight))
    wire("tumour_voxel_link", np.array(tv_src), np.array(tv_dst), np.array(tv_w))

    # 4b-ii. Immune-to-nearest-4-voxels coupling
    imm_xy = np.stack([ix, iy], axis=-1)
    iv_src, iv_dst, iv_w = [], [], []
    for mi in range(n_imm):
        dists = np.sum((vox_xy - imm_xy[mi]) ** 2, axis=-1)
        nearest4 = np.argsort(dists)[:4]
        inv = 1.0 / (np.sqrt(dists[nearest4]) + 1.0)
        inv /= inv.sum()
        for v_idx, weight in zip(nearest4, inv, strict=True):
            iv_src.append(mi)
            iv_dst.append(int(v_idx))
            iv_w.append(float(weight))
    wire("immune_voxel_link", np.array(iv_src), np.array(iv_dst), np.array(iv_w))

    # 4c. Immune-to-nearest-K tumour contact graph
    k_nbr = min(n_tum, 8)
    it_src, it_dst, it_w = [], [], []
    for mi in range(n_imm):
        dists = np.sum((tum_xy - imm_xy[mi]) ** 2, axis=-1)
        nearest_k = np.argsort(dists)[:k_nbr]
        w_k = np.exp(-np.sqrt(dists[nearest_k]) / 100.0)
        w_k /= w_k.sum()
        for t_idx, weight in zip(nearest_k, w_k, strict=True):
            it_src.append(mi)
            it_dst.append(int(t_idx))
            it_w.append(float(weight))
    wire("immune_tumour_contact", np.array(it_src), np.array(it_dst), np.array(it_w))

    return state, statics


def make_2d_inputs(onto: Ontology, steps: int) -> dict[str, dict[str, jax.Array]]:
    """Build per-step Tier-1 institution arrays strictly from the checked ontology declarations."""
    insts: dict[str, jax.Array] = {}
    for name, entry in onto.of_type(Institution).items():
        if entry.value is not None:
            insts[name] = jnp.full((steps,), float(entry.value), dtype=jnp.float64)
    return {"institutions": insts}


def make_2d_dates(steps: int, iso_date: str = "2021-11-29") -> tuple[str, ...]:
    """Return one ISO calendar date per simulation step for Tier-1 validity checks (rule O3)."""
    return (iso_date,) * steps
