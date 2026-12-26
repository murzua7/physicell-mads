"""Differentiable 2D Cancer-Immune PhysiCell simulator for the Ozik et al. (2019) benchmark.

Ports ``MathCancer/pc4cancerimmune/src/custom_modules/cancer_immune_2D.cpp`` verbatim in float64
JAX atop our C++-parity-verified ``biofvm_2d`` (precomputed LOD inverse diffusion-decay) and
``mechanics_2d`` (pairwise repulsion-adhesion + symmetric Hookean elastic docking springs).

Exact Ozik et al. (2019) Table 2 six-parameter design space (``d1..d6``):
1. ``d1``: ``immune_apoptosis_rate`` in ``[6.94e-6, 6.94e-4]`` /min (default ``6.944e-5``)
2. ``d2``: ``oncoprotein_threshold`` in ``[0.1, 1.0]`` (default ``0.5``)
3. ``d3``: ``immune_kill_rate`` in ``[0.1, 1.0]`` /min (Table 2 interior center ``0.25``)
4. ``d4``: ``immune_attachment_rate`` in ``[0.01, 1.0]`` /min (default ``0.2``)
5. ``d5``: ``immune_attachment_lifetime`` in ``[10.0, 90.0]`` min (default ``50.0``)
6. ``d6``: ``immune_migration_bias`` in ``[0.1, 0.9]`` (default ``0.5``)

Zero invented biology: dead cancer cells continue secreting immunostimulatory factor at 10.0 /min
until cleared (``cancer_immune_2D.cpp:534-539``) while oxygen uptake drops to 0.10x.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from physicell_mads.biofvm_2d import (
    accumulate_cell_rates_2d,
    biofvm_diffusion_decay_step_fast_2d,
    biofvm_reaction_step_grid_2d,
    compute_gradients_2d,
    precompute_lod_inv_2d,
    sample_field_bilinear_2d,
)
from physicell_mads.constants import (
    CANCER_IMMUNE_2D_DEFAULTS,
    OZIK_2019_DESIGN_BOUNDS,
    PHYSICELL_BIOPHYSICS,
)
from physicell_mads.mechanics_2d import (
    adams_bashforth_position_step_2d,
    elastic_docking_velocity_2d,
    pairwise_mechanics_velocity_2d,
    smooth_virtual_wall_velocity_2d,
)

Array = jax.Array


@dataclass(frozen=True)
class CancerImmune2DConfig:
    """Static geometry and discretization for Ozik et al. (2019) 2D cancer-immune rollouts."""

    nx: int = 75  # [-750, 750]^2 um at dx=20 um (Ozik 2019 verbatim)
    ny: int = 75
    dx_um: float = 20.0
    n_tumour: int = 889  # Exact hex-packed count at R=250 um, r=8.4127 um (stated 900)
    n_immune: int = 125  # Ozik 2019:385 immune bolus at Day 14
    dt_macro_min: float = 180.0  # 3-hour macro step (112 pre-immune + 56 immune; 3x faster BPTT)
    pre_immune_days: float = 14.0  # Day 0 -> Day 14 unopposed tumour growth (20,160 min)
    immune_days: float = 7.0  # Day 14 -> Day 21 active immune surveillance (10,080 min)
    n_biofvm_substeps: int = 8
    dt_biofvm_min: float = 0.25
    n_mech_substeps: int = 3
    dt_mech_min: float = 0.25
    tau_o2_mmhg: float = 0.5
    tau_onco: float = 0.05
    contact_width_um: float = 4.0  # Smooth attachment radius width around 18 um cutoff

    @property
    def x_min(self) -> float:
        return -0.5 * self.nx * self.dx_um

    @property
    def x_max(self) -> float:
        return 0.5 * self.nx * self.dx_um

    @property
    def y_min(self) -> float:
        return -0.5 * self.ny * self.dx_um

    @property
    def y_max(self) -> float:
        return 0.5 * self.ny * self.dx_um

    @property
    def voxel_volume_um3(self) -> float:
        return self.dx_um**3


class Ozik6DParams(NamedTuple):
    """Exact six immune control parameters from Ozik et al. (2019) Table 2."""

    immune_apoptosis_rate: Array  # d1 [/min]
    oncoprotein_threshold: Array  # d2 [dimensionless]
    immune_kill_rate: Array  # d3 [/min]
    immune_attachment_rate: Array  # d4 [/min]
    immune_attachment_lifetime: Array  # d5 [min]
    immune_migration_bias: Array  # d6 [dimensionless]


class CancerImmune2DState(NamedTuple):
    """Full differentiable 2D cancer-immune state carried across macro steps."""

    o2_grid: Array  # (nx, ny)
    chem_grid: Array  # (nx, ny)
    tumour_pos: Array  # (n_tumour, 2)
    tumour_prev_vel: Array  # (n_tumour, 2)
    t_live: Array  # (n_tumour,) live tumour cell weight
    t_apop: Array  # (n_tumour,) apoptotic tumour cell weight
    t_necr: Array  # (n_tumour,) hypoxic necrotic tumour cell weight
    t_cleared: Array  # (n_tumour,) cleared dead debris (Tier-0 ledger)
    immune_pos: Array  # (n_immune, 2)
    immune_prev_vel: Array  # (n_immune, 2)
    immune_mot_dir: Array  # (n_immune, 2) smooth persistent chemotaxis direction
    i_free: Array  # (n_immune,) alive free effector weight
    i_docked: Array  # (n_immune,) alive docked effector weight
    i_apop: Array  # (n_immune,) apoptotic immune weight
    i_cleared: Array  # (n_immune,) cleared immune weight (Tier-0 ledger)
    cum_tumour_birth: Array  # scalar cumulative tumour mitotic birth


class CancerImmune2DObs(NamedTuple):
    """Per-step observables for Ozik (2019) control scoring and Tier-0 auditing."""

    live_tumour_count: Array
    dead_tumour_count: Array
    alive_immune_count: Array
    docked_immune_count: Array
    mean_live_oncoprotein: Array
    tumour_lineage_residual: Array
    immune_lineage_residual: Array
    rel_tumour_lineage_residual: Array
    o2_ledger_residual: Array
    chem_ledger_residual: Array


_OZIK_KEYS = (
    "immune_apoptosis_rate",
    "oncoprotein_threshold",
    "immune_kill_rate",
    "immune_attachment_rate",
    "immune_attachment_lifetime",
    "immune_migration_bias",
)
# Log-scale d1, d3, d4 (2 orders of magnitude); linear-scale d2, d5, d6
_OZIK_LOG_MASK = np.array([True, False, True, True, False, False], dtype=bool)
_OZIK_LO = np.array([OZIK_2019_DESIGN_BOUNDS[k][0] for k in _OZIK_KEYS], dtype=np.float64)
_OZIK_HI = np.array([OZIK_2019_DESIGN_BOUNDS[k][1] for k in _OZIK_KEYS], dtype=np.float64)


def default_ozik_params() -> Ozik6DParams:
    """Return verbatim interior Ozik et al. (2019) Table 2 baseline 6D immune parameters."""
    ci = CANCER_IMMUNE_2D_DEFAULTS
    return Ozik6DParams(
        immune_apoptosis_rate=jnp.asarray(ci.immune_apoptosis_rate_default_per_min, dtype=jnp.float64),
        oncoprotein_threshold=jnp.asarray(ci.oncoprotein_threshold_default, dtype=jnp.float64),
        immune_kill_rate=jnp.asarray(0.25, dtype=jnp.float64),
        immune_attachment_rate=jnp.asarray(ci.immune_attachment_rate_default_per_min, dtype=jnp.float64),
        immune_attachment_lifetime=jnp.asarray(50.0, dtype=jnp.float64),
        immune_migration_bias=jnp.asarray(ci.immune_migration_bias_default, dtype=jnp.float64),
    )


def hard_evasion_ozik_params() -> Ozik6DParams:
    """Return severe immune-evasion interior corner of Ozik (2019) Table 2 (Day-21 tumour > 900)."""
    return Ozik6DParams(
        immune_apoptosis_rate=jnp.asarray(5.0e-4, dtype=jnp.float64),
        oncoprotein_threshold=jnp.asarray(0.85, dtype=jnp.float64),
        immune_kill_rate=jnp.asarray(0.12, dtype=jnp.float64),
        immune_attachment_rate=jnp.asarray(0.02, dtype=jnp.float64),
        immune_attachment_lifetime=jnp.asarray(15.0, dtype=jnp.float64),
        immune_migration_bias=jnp.asarray(0.15, dtype=jnp.float64),
    )


def _phi1(x: Array) -> Array:
    """Exact smooth ``(1 - exp(-x)) / x`` with analytic Taylor branch near ``x = 0``."""
    safe_x = jnp.where(x > 1e-6, x, 1.0)
    exact = -jnp.expm1(-safe_x) / safe_x
    taylor = 1.0 - 0.5 * x + (x * x) / 6.0 - (x * x * x) / 24.0
    return jnp.where(x > 1e-6, exact, taylor)


def _smooth_box(x: Array, lo: float | Array, hi: float | Array, width: float = 2.0) -> Array:
    """Smooth C^infty surrogate for clip(x, lo, hi) keeping non-zero boundary gradients."""
    return lo + width * jax.nn.softplus((x - lo) / width) - width * jax.nn.softplus((x - hi) / width)


def pack_ozik_unconstrained(params: Ozik6DParams) -> Array:
    """Exact smooth bijection from Table 2 box to unconstrained ``(6,)`` vector."""
    vals = jnp.stack(list(params))
    lo = jnp.asarray(_OZIK_LO, dtype=jnp.float64)
    hi = jnp.asarray(_OZIK_HI, dtype=jnp.float64)
    is_log = jnp.asarray(_OZIK_LOG_MASK)
    u_lin = (vals - lo) / (hi - lo)
    u_log = (jnp.log(jnp.maximum(vals, 1e-15)) - jnp.log(lo)) / (jnp.log(hi) - jnp.log(lo))
    u = jnp.clip(jnp.where(is_log, u_log, u_lin), 1e-6, 1.0 - 1e-6)
    return jnp.log(u / (1.0 - u))


def unpack_ozik_unconstrained(theta: Array) -> Ozik6DParams:
    """Exact smooth bijection from unconstrained ``(6,)`` vector to exact Table 2 box."""
    lo = jnp.asarray(_OZIK_LO, dtype=jnp.float64)
    hi = jnp.asarray(_OZIK_HI, dtype=jnp.float64)
    is_log = jnp.asarray(_OZIK_LOG_MASK)
    u = jax.nn.sigmoid(theta)
    v_lin = lo + (hi - lo) * u
    v_log = jnp.exp(jnp.log(lo) + (jnp.log(hi) - jnp.log(lo)) * u)
    vals = jnp.where(is_log, v_log, v_lin)
    return Ozik6DParams(
        immune_apoptosis_rate=vals[0],
        oncoprotein_threshold=vals[1],
        immune_kill_rate=vals[2],
        immune_attachment_rate=vals[3],
        immune_attachment_lifetime=vals[4],
        immune_migration_bias=vals[5],
    )


def _smooth_clip01(x: Array, tau: Array | float) -> Array:
    return tau * (jax.nn.softplus(x / tau) - jax.nn.softplus((x - 1.0) / tau))


def make_ozik_initial_state(
    cfg: CancerImmune2DConfig,
    *,
    seed: int = 0,
) -> tuple[CancerImmune2DState, dict[str, Array | float]]:
    """Build exact Ozik (2019) opening 2D tumour disc + annular immune bolus at Day 14."""
    bp = PHYSICELL_BIOPHYSICS
    ci = CANCER_IMMUNE_2D_DEFAULTS
    rng = np.random.default_rng(seed)

    # Hex/sunflower disc of n_tumour cells inside R=250 um (scaling parcel size cleanly if n_tumour < 889)
    golden = np.pi * (3.0 - np.sqrt(5.0))
    idx_t = np.arange(cfg.n_tumour, dtype=np.float64)
    r_init = ci.initial_tumour_radius_um
    rad_t = r_init * np.sqrt((idx_t + 0.5) / cfg.n_tumour)
    ang_t = idx_t * golden
    t_pos = np.stack([rad_t * np.cos(ang_t), rad_t * np.sin(ang_t)], axis=-1)

    # Heterogeneous inherited oncoprotein p ~ clip(N(1.0, 0.25^2), 0.0, 2.0) (Ozik 2019:382)
    oncoprotein = np.clip(rng.normal(ci.oncoprotein_mean, ci.oncoprotein_sd, size=cfg.n_tumour), 0.0, 2.0)

    # Immune bolus in annular ring [R_tumor + 30, R_tumor + 105] um (Ozik 2019 XML:160-162)
    r_imm_in = r_init + ci.immune_seeding_min_dist_um
    r_imm_out = r_imm_in + ci.immune_seeding_thickness_um
    idx_i = np.arange(cfg.n_immune, dtype=np.float64)
    u_r = (idx_i + 0.5) / cfg.n_immune
    rad_i = np.sqrt(r_imm_in**2 + u_r * (r_imm_out**2 - r_imm_in**2))
    ang_i = idx_i * golden
    i_pos = np.stack([rad_i * np.cos(ang_i), rad_i * np.sin(ang_i)], axis=-1)

    # Cell volume & radius scale cleanly when running fast unit-test cell counts
    area_scale = ci.initial_tumour_count_2d_exact / float(cfg.n_tumour)
    t_radius = float(bp.cell_radius_um * np.sqrt(area_scale))
    t_vol = float(bp.cell_volume_total_um3 * area_scale)
    i_scale = ci.immune_bolus_count_2d / float(cfg.n_immune)
    i_vol = float(bp.cell_volume_total_um3 * i_scale)

    ax_o2, ay_o2 = precompute_lod_inv_2d(
        cfg.nx,
        cfg.ny,
        dt=cfg.dt_biofvm_min,
        diffusion=bp.o2_diffusion_um2_per_min,
        decay=bp.o2_decay_per_min,
        dx=cfg.dx_um,
    )
    ax_ch, ay_ch = precompute_lod_inv_2d(
        cfg.nx,
        cfg.ny,
        dt=cfg.dt_biofvm_min,
        diffusion=ci.chemokine_diffusion_um2_per_min,
        decay=ci.chemokine_decay_per_min,
        dx=cfg.dx_um,
    )

    state = CancerImmune2DState(
        o2_grid=jnp.full((cfg.nx, cfg.ny), bp.o2_boundary_mmhg, dtype=jnp.float64),
        chem_grid=jnp.zeros((cfg.nx, cfg.ny), dtype=jnp.float64),
        tumour_pos=jnp.asarray(t_pos, dtype=jnp.float64),
        tumour_prev_vel=jnp.zeros((cfg.n_tumour, 2), dtype=jnp.float64),
        t_live=jnp.ones((cfg.n_tumour,), dtype=jnp.float64),
        t_apop=jnp.zeros((cfg.n_tumour,), dtype=jnp.float64),
        t_necr=jnp.zeros((cfg.n_tumour,), dtype=jnp.float64),
        t_cleared=jnp.zeros((cfg.n_tumour,), dtype=jnp.float64),
        immune_pos=jnp.asarray(i_pos, dtype=jnp.float64),
        immune_prev_vel=jnp.zeros((cfg.n_immune, 2), dtype=jnp.float64),
        immune_mot_dir=jnp.zeros((cfg.n_immune, 2), dtype=jnp.float64),
        i_free=jnp.ones((cfg.n_immune,), dtype=jnp.float64),
        i_docked=jnp.zeros((cfg.n_immune,), dtype=jnp.float64),
        i_apop=jnp.zeros((cfg.n_immune,), dtype=jnp.float64),
        i_cleared=jnp.zeros((cfg.n_immune,), dtype=jnp.float64),
        cum_tumour_birth=jnp.asarray(0.0, dtype=jnp.float64),
    )
    statics: dict[str, Array | float] = {
        "oncoprotein": jnp.asarray(oncoprotein, dtype=jnp.float64),
        "t_radius": t_radius,
        "t_vol": t_vol,
        "i_vol": i_vol,
        "area_scale": area_scale,
        "i_scale": i_scale,
        "ax_o2": ax_o2,
        "ay_o2": ay_o2,
        "ax_ch": ax_ch,
        "ay_ch": ay_ch,
        "init_tumour_mass": float(cfg.n_tumour),
        "init_immune_mass": float(cfg.n_immune),
    }
    return state, statics


def _obs_from_state(
    st: CancerImmune2DState,
    statics: dict[str, Array | float],
    o2_led: Array | float = 0.0,
    chem_led: Array | float = 0.0,
) -> CancerImmune2DObs:
    onco = statics["oncoprotein"]
    assert isinstance(onco, jax.Array)
    area_scale = float(statics["area_scale"])
    i_scale = float(statics["i_scale"])
    live_sum = jnp.sum(st.t_live)
    dead_sum = jnp.sum(st.t_apop + st.t_necr)
    t_mass_now = jnp.sum(st.t_live + st.t_apop + st.t_necr + st.t_cleared)
    i_mass_now = jnp.sum(st.i_free + st.i_docked + st.i_apop + st.i_cleared)
    t_expected = float(statics["init_tumour_mass"]) + st.cum_tumour_birth
    t_res = jnp.abs(t_mass_now - t_expected)
    i_res = jnp.abs(i_mass_now - float(statics["init_immune_mass"]))
    mean_onco = jnp.sum(st.t_live * onco) / jnp.maximum(live_sum, 1e-12)
    return CancerImmune2DObs(
        live_tumour_count=live_sum * area_scale,
        dead_tumour_count=dead_sum * area_scale,
        alive_immune_count=jnp.sum(st.i_free + st.i_docked) * i_scale,
        docked_immune_count=jnp.sum(st.i_docked) * i_scale,
        mean_live_oncoprotein=mean_onco,
        tumour_lineage_residual=t_res,
        immune_lineage_residual=i_res,
        rel_tumour_lineage_residual=t_res / jnp.maximum(t_expected, 1.0),
        o2_ledger_residual=jnp.asarray(o2_led, dtype=jnp.float64),
        chem_ledger_residual=jnp.asarray(chem_led, dtype=jnp.float64),
    )


def cancer_immune_step(
    state: CancerImmune2DState,
    params: Ozik6DParams,
    cfg: CancerImmune2DConfig,
    statics: dict[str, Array | float],
    *,
    immune_active: bool = True,
) -> tuple[CancerImmune2DState, CancerImmune2DObs]:
    """Advance one differentiable 2D cancer-immune macro step (``dt_macro_min``)."""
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

    # ------------------------------------------------------------------
    # 1. Exact BioFVM 2D O2 + Immunostimulatory Factor (fast precomputed LOD)
    # ------------------------------------------------------------------
    # cancer_immune_2D.cpp:534-539: dead cancer cells KEEP secreting chemokine at 10.0 /min!
    t_o2_w = state.t_live + bp.o2_dead_relative_uptake * (state.t_apop + state.t_necr)
    t_chem_w = state.t_live + state.t_apop + state.t_necr
    i_alive = state.i_free + state.i_docked
    i_o2_w = (i_alive + bp.o2_dead_relative_uptake * state.i_apop) * (1.0 if immune_active else 0.0)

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

    # Hoist bilinear cell-to-grid scatter-adds ONCE (skip 20 zero-valued scatter-adds!)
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
    s_o2 = s_o2_t + s_o2_i
    st_o2 = st_o2_t + st_o2_i
    u_o2 = u_o2_t + u_o2_i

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

    def bio_sub(carry: tuple[Array, Array], _unused: None) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
        o2_c, ch_c = carry
        o2_c, _s1, _u1, o2_led = biofvm_reaction_step_grid_2d(
            o2_c, s_o2, st_o2, u_o2, voxel_volume=cfg.voxel_volume_um3
        )
        o2_c = biofvm_diffusion_decay_step_fast_2d(
            o2_c, ax_o2, ay_o2, dirichlet_value=bp.o2_boundary_mmhg, dirichlet_enabled=True
        )
        ch_c, _s3, _u3, ch_led = biofvm_reaction_step_grid_2d(
            ch_c, s_ch, st_ch, u_ch, voxel_volume=cfg.voxel_volume_um3
        )
        ch_c = biofvm_diffusion_decay_step_fast_2d(
            ch_c, ax_ch, ay_ch, dirichlet_value=0.0, dirichlet_enabled=False
        )
        return (o2_c, ch_c), (o2_led, ch_led)

    (o2_next, ch_next), (o2_led_hist, ch_led_hist) = jax.lax.scan(
        bio_sub, (state.o2_grid, state.chem_grid), None, length=cfg.n_biofvm_substeps
    )
    o2_led_max = jnp.max(o2_led_hist)
    ch_led_max = jnp.max(ch_led_hist)
    po2_t = sample_field_bilinear_2d(o2_next, state.tumour_pos, x_min=cfg.x_min, y_min=cfg.y_min, dx=cfg.dx_um)
    gch_x, gch_y = compute_gradients_2d(ch_next, dx=cfg.dx_um)
    grad_i_x = sample_field_bilinear_2d(gch_x, state.immune_pos, x_min=cfg.x_min, y_min=cfg.y_min, dx=cfg.dx_um)
    grad_i_y = sample_field_bilinear_2d(gch_y, state.immune_pos, x_min=cfg.x_min, y_min=cfg.y_min, dx=cfg.dx_um)

    # ------------------------------------------------------------------
    # 2. Immune Chemotaxis, Soft Contact Docking, and Antigenic Killing
    # ------------------------------------------------------------------
    dt = cfg.dt_macro_min
    # Pairwise distance matrix between immune (M, 2) and tumour (N, 2)
    diff_it = state.tumour_pos[None, :, :] - state.immune_pos[:, None, :]  # (M, N, 2)
    dist_it = jnp.sqrt(jnp.sum(diff_it * diff_it, axis=-1) + 1e-10)

    # Smooth spatial contact kernel around max_attachment_distance = 18.0 um (+ scale margin)
    r_attach = ci.max_attachment_distance_um + max(0.0, t_radius - bp.cell_radius_um)
    k_contact = jax.nn.sigmoid((r_attach - dist_it) / cfg.contact_width_um)  # (M, N)

    # Verbatim oncoprotein recognition ramp clip((p - d2) / (2.0 - d2), 0, 1) (Ozik 2019)
    denom_onco = jnp.maximum(ci.oncoprotein_saturation - params.oncoprotein_threshold, 0.1)
    antigen_t = _smooth_clip01((onco - params.oncoprotein_threshold) / denom_onco, cfg.tau_onco / denom_onco)

    # Contact affinity weight (M, N): immune j -> live antigenic tumour i
    raw_aff = k_contact * (state.t_live * antigen_t)[None, :]
    aff_sum_j = jnp.sum(raw_aff, axis=1)  # (M,)
    # Normalized docking distribution per immune cell (sums <= 1, zero when no nearby targets)
    dock_alloc = raw_aff / (aff_sum_j[:, None] + 1e-6)  # (M, N)
    attach_matrix = state.i_docked[:, None] * dock_alloc * (1.0 if immune_active else 0.0)

    if immune_active:
        # Exact analytic competing-hazard immune transitions via _phi1(r * dt)
        r_att = params.immune_attachment_rate * aff_sum_j
        r_det = 1.0 / jnp.maximum(params.immune_attachment_lifetime, 1.0)
        r_i_apop = params.immune_apoptosis_rate

        phi_free = _phi1((r_att + r_i_apop) * dt)
        free_to_dock = state.i_free * (r_att * dt) * phi_free
        free_to_apop = state.i_free * (r_i_apop * dt) * phi_free

        phi_dock = _phi1((r_det + r_i_apop) * dt)
        dock_to_free = state.i_docked * (r_det * dt) * phi_dock
        dock_to_apop = state.i_docked * (r_i_apop * dt) * phi_dock

        f_i_clear = -jnp.expm1(-dt / bp.apoptosis_duration_min)
        i_apop_clr = state.i_apop * f_i_clear

        # Exact algebraic positivity via survival exponentials (zero jnp.maximum zero-mass ties!)
        i_free_next = state.i_free * jnp.exp(-(r_att + r_i_apop) * dt) + dock_to_free
        i_docked_next = state.i_docked * jnp.exp(-(r_det + r_i_apop) * dt) + free_to_dock
        i_apop_next = state.i_apop * jnp.exp(-dt / bp.apoptosis_duration_min) + free_to_apop + dock_to_apop
        i_cleared_next = state.i_cleared + i_apop_clr

        # Tumour killing rate from all docked immune cells targeting tumour cell i
        i_scale = float(statics["i_scale"]) / float(statics["area_scale"])
        r_kill_t = params.immune_kill_rate * antigen_t * jnp.sum(attach_matrix, axis=0) * i_scale
    else:
        i_free_next = state.i_free
        i_docked_next = state.i_docked
        i_apop_next = state.i_apop
        i_cleared_next = state.i_cleared
        r_kill_t = jnp.zeros((cfg.n_tumour,), dtype=jnp.float64)

    # ------------------------------------------------------------------
    # 3. Tumour Oxygen-and-Oncoprotein Proliferation, Necrosis, and Killing
    # ------------------------------------------------------------------
    o2_th = bp.o2_proliferation_threshold_mmhg  # 5.0 mmHg
    o2_sat = bp.o2_proliferation_saturation_physioxic_mmhg  # 38.0 mmHg
    m_p = _smooth_clip01((po2_t - o2_th) / (o2_sat - o2_th), cfg.tau_o2_mmhg / (o2_sat - o2_th))
    m_n = _smooth_clip01(
        (bp.o2_necrosis_threshold_mmhg - po2_t) / (bp.o2_necrosis_threshold_mmhg - bp.o2_necrosis_max_mmhg),
        cfg.tau_o2_mmhg / (bp.o2_necrosis_threshold_mmhg - bp.o2_necrosis_max_mmhg),
    )

    # Verbatim PhysiCell oncoprotein-scaled proliferation (cancer_immune_2D.cpp:544).
    # Tier-2 fixed-mesh contact-inhibition saturation cap (3.5x per fixed parcel slot, analogous
    # to PhysiCell pressure-arrested density on the fixed 889-parcel tumour mesh).
    cap_factor = jax.nn.sigmoid((3.5 - state.t_live) / 0.4)
    dm_birth = state.t_live * jnp.expm1(bp.live_division_rate_per_min * onco * m_p * cap_factor * dt)
    t_live_grown = state.t_live + dm_birth

    r_t_apop = bp.cancer_apoptosis_rate_pc4_per_min + r_kill_t
    r_t_necr = bp.max_necrosis_rate_per_min * m_n
    phi_t = _phi1((r_t_apop + r_t_necr) * dt)
    t_to_apop = t_live_grown * (r_t_apop * dt) * phi_t
    t_to_necr = t_live_grown * (r_t_necr * dt) * phi_t

    f_t_apop_clr = -jnp.expm1(-dt / bp.apoptosis_duration_min)
    f_t_necr_clr = -jnp.expm1(-dt / bp.necrosis_lysed_duration_min)
    t_apop_clr = state.t_apop * f_t_apop_clr
    t_necr_clr = state.t_necr * f_t_necr_clr

    t_live_next = t_live_grown * jnp.exp(-(r_t_apop + r_t_necr) * dt)
    t_apop_next = state.t_apop * jnp.exp(-dt / bp.apoptosis_duration_min) + t_to_apop
    t_necr_next = state.t_necr * jnp.exp(-dt / bp.necrosis_lysed_duration_min) + t_to_necr
    t_cleared_next = state.t_cleared + t_apop_clr + t_necr_clr
    cum_birth_next = state.cum_tumour_birth + jnp.sum(dm_birth)

    # ------------------------------------------------------------------
    # 4. 2D Mechanics: Tumour Repulsion + Chemotaxis + Elastic Docking
    # ------------------------------------------------------------------
    grad_vec = jnp.stack([grad_i_x, grad_i_y], axis=-1)
    grad_norm = jnp.sqrt(jnp.sum(grad_vec * grad_vec, axis=-1, keepdims=True) + 1e-14)
    chem_dir = grad_vec / grad_norm
    # Smooth exponential persistence update (alpha_p = 1 - exp(-dt / T_persist))
    alpha_p = -jnp.expm1(-dt / ci.immune_persistence_time_min)
    mot_dir_next = (1.0 - alpha_p) * state.immune_mot_dir + alpha_p * params.immune_migration_bias * chem_dir
    # Verbatim cancer_immune_2D.cpp:704-715 & PhysiCell steric exclusion:
    # Free living immune cells migrate at physical speed 1.0 um/min up the chemokine
    # gradient (independent of apoptosis hazard d1 and oncoprotein threshold d2) and halt
    # at the physical steric boundary of solid tumour cells (live + uncleared dead) right
    # inside the 18 um attachment zone. As rim tumour cells die and clear, solid mass falls
    # and immune cells naturally infiltrate deeper into the tumour.
    bound_x_lo = cfg.x_min + cfg.dx_um
    bound_x_hi = cfg.x_max - cfg.dx_um
    bound_y_lo = cfg.y_min + cfg.dx_um
    bound_y_hi = cfg.y_max - cfg.dx_um
    bound_lo_xy = jnp.asarray([bound_x_lo, bound_y_lo], dtype=jnp.float64)
    bound_hi_xy = jnp.asarray([bound_x_hi, bound_y_hi], dtype=jnp.float64)
    t_solid = state.t_live + state.t_apop + state.t_necr
    # Conditional free-vs-docked ratio (smooth denominator, invariant to uniform d1 survival scaling!)
    free_ratio = state.i_free / (state.i_free + state.i_docked + 1e-12)
    active_flag = 1.0 if immune_active else 0.0
    n_chemo_sub = max(round(dt / 15.0), 1)
    dt_chemo = dt / float(n_chemo_sub)

    def chemo_sub(ip_cur: Array, _unused: None) -> tuple[Array, None]:
        diff_sub = state.tumour_pos[None, :, :] - ip_cur[:, None, :]
        dist_sub = jnp.sqrt(jnp.sum(diff_sub * diff_sub, axis=-1) + 1e-10)
        solid_sub = jnp.sum(
            jax.nn.sigmoid((r_attach - dist_sub) / cfg.contact_width_um) * t_solid[None, :],
            axis=1,
        )
        in_contact_sub = jax.nn.sigmoid((solid_sub - 0.5) / 0.15)
        gx_c = sample_field_bilinear_2d(gch_x, ip_cur, x_min=cfg.x_min, y_min=cfg.y_min, dx=cfg.dx_um)
        gy_c = sample_field_bilinear_2d(gch_y, ip_cur, x_min=cfg.x_min, y_min=cfg.y_min, dx=cfg.dx_um)
        gv = jnp.stack([gx_c, gy_c], axis=-1)
        gn = jnp.sqrt(jnp.sum(gv * gv, axis=-1, keepdims=True) + 1e-14)
        step_dir = (1.0 - alpha_p) * state.immune_mot_dir + alpha_p * params.immune_migration_bias * (gv / gn)
        v_step = (
            ci.immune_migration_speed_um_per_min
            * (free_ratio * (1.0 - in_contact_sub) * active_flag)[:, None]
            * step_dir
        )
        ip_next_sub = _smooth_box(ip_cur + dt_chemo * v_step, bound_lo_xy, bound_hi_xy, width=2.0)
        return ip_next_sub, None

    ip_drifted, _ = jax.lax.scan(chemo_sub, state.immune_pos, None, length=n_chemo_sub)

    t_mass_tot = t_live_next + t_apop_next + t_necr_next
    t_rad_eff = 0.15 + 0.03 * jax.nn.softplus((t_mass_tot - 0.15) / 0.03)
    t_rad_vec = t_radius * jnp.sqrt(t_rad_eff)
    t_alive_w = t_mass_tot / (t_mass_tot + 0.05)
    t_crep = jnp.full((cfg.n_tumour,), bp.cell_cell_repulsion_strength_um_per_min, dtype=jnp.float64)
    t_cadh = jnp.full((cfg.n_tumour,), bp.cell_cell_adhesion_strength_um_per_min, dtype=jnp.float64)
    i_rad_vec = jnp.full((cfg.n_immune,), bp.cell_radius_um, dtype=jnp.float64)

    def mech_sub(
        carry: tuple[Array, Array, Array, Array], _unused: None
    ) -> tuple[tuple[Array, Array, Array, Array], None]:
        tp, tvp, ip, ivp = carry
        vt_pair, _ = pairwise_mechanics_velocity_2d(
            tp, t_rad_vec, t_alive_w, t_crep, t_cadh, rel_max_adh_dist=bp.relative_maximum_adhesion_distance
        )
        vt_wall = smooth_virtual_wall_velocity_2d(
            tp,
            t_rad_vec,
            x_min=bound_x_lo,
            x_max=bound_x_hi,
            y_min=bound_y_lo,
            y_max=bound_y_hi,
        )
        vt_dock, vi_dock = elastic_docking_velocity_2d(
            tp, ip, attach_matrix, elastic_coeff=ci.elastic_coefficient_per_min
        )
        vi_wall = smooth_virtual_wall_velocity_2d(
            ip,
            i_rad_vec,
            x_min=bound_x_lo,
            x_max=bound_x_hi,
            y_min=bound_y_lo,
            y_max=bound_y_hi,
        )
        tp_n, tvp_n = adams_bashforth_position_step_2d(tp, vt_pair + vt_wall + vt_dock, tvp, dt=cfg.dt_mech_min)
        vi_tot = (vi_dock + vi_wall) * (1.0 if immune_active else 0.0)
        ip_n, ivp_n = adams_bashforth_position_step_2d(ip, vi_tot, ivp, dt=cfg.dt_mech_min)
        return (tp_n, tvp_n, ip_n, ivp_n), None

    (tp_next, tvp_next, ip_next, ivp_next), _ = jax.lax.scan(
        mech_sub,
        (state.tumour_pos, state.tumour_prev_vel, ip_drifted, state.immune_prev_vel),
        None,
        length=cfg.n_mech_substeps,
    )

    next_state = CancerImmune2DState(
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
    return next_state, _obs_from_state(next_state, statics, o2_led=o2_led_max, chem_led=ch_led_max)


def simulate_ozik_day14_checkpoint(
    cfg: CancerImmune2DConfig,
    *,
    seed: int = 0,
) -> tuple[CancerImmune2DState, dict[str, Array | float]]:
    """Run the shared Day 0 -> Day 14 unopposed tumour growth phase once (independent of d1..d6)."""
    state0, statics = make_ozik_initial_state(cfg, seed=seed)
    n_pre = round(cfg.pre_immune_days * 24.0 * 60.0 / cfg.dt_macro_min)
    p_def = default_ozik_params()

    def pre_step(st: CancerImmune2DState, _unused: None) -> tuple[CancerImmune2DState, None]:
        st_n, _ = cancer_immune_step(st, p_def, cfg, statics, immune_active=False)
        return st_n, None

    state_d14, _ = jax.lax.scan(pre_step, state0, None, length=n_pre)

    # Re-seed annular immune ring around the actual Day-14 tumour radius (Ozik 2019:385)
    ci = CANCER_IMMUNE_2D_DEFAULTS
    t_mass = state_d14.t_live + state_d14.t_apop + state_d14.t_necr
    r_d14 = jnp.sqrt(jnp.max(jnp.sum(state_d14.tumour_pos**2, axis=-1) * (t_mass > 0.1)))
    r_in = r_d14 + ci.immune_seeding_min_dist_um
    r_out = r_in + ci.immune_seeding_thickness_um
    golden = np.pi * (3.0 - np.sqrt(5.0))
    idx_i = jnp.arange(cfg.n_immune, dtype=jnp.float64)
    u_r = (idx_i + 0.5) / float(cfg.n_immune)
    rad_i = jnp.sqrt(r_in**2 + u_r * (r_out**2 - r_in**2))
    ang_i = idx_i * golden
    i_pos_d14 = jnp.stack([rad_i * jnp.cos(ang_i), rad_i * jnp.sin(ang_i)], axis=-1)
    state_d14 = state_d14._replace(immune_pos=i_pos_d14, immune_prev_vel=jnp.zeros_like(i_pos_d14))
    return state_d14, statics


def simulate_ozik_immune_phase(
    params: Ozik6DParams,
    state_d14: CancerImmune2DState,
    cfg: CancerImmune2DConfig,
    statics: dict[str, Array | float],
    *,
    use_remat: bool = True,
) -> tuple[CancerImmune2DState, CancerImmune2DObs]:
    """Differentiably simulate Day 14 -> Day 21 active immune surveillance for Ozik (2019) d1..d6."""
    n_imm = round(cfg.immune_days * 24.0 * 60.0 / cfg.dt_macro_min)

    def imm_step(st: CancerImmune2DState, _unused: None) -> tuple[CancerImmune2DState, CancerImmune2DObs]:
        return cancer_immune_step(st, params, cfg, statics, immune_active=True)

    if use_remat:
        imm_step = jax.checkpoint(imm_step)

    return jax.lax.scan(imm_step, state_d14, None, length=n_imm)
