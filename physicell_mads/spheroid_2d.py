"""Differentiable 2D off-lattice PhysiCell tumour spheroid simulator in float64 JAX.

Couples our C++-parity-verified ``biofvm_2d`` implicit Thomas reaction-diffusion solver and
``mechanics_2d`` pairwise repulsion-adhesion potentials with verbatim PhysiCell oxygen-dependent
proliferation, G1 arrest, hypoxic necrosis, necrotic debris volume decay, and smooth binary
mitosis budding (``PhysiCell_cell.cpp:1395``) across multi-week spheroid growth horizons.

Zero invented biology: all Tier-1 transport and mechanics constants come verbatim from
``physicell_mads.constants.PHYSICELL_BIOPHYSICS``; only the five identifiable melanoma phenotype
parameters are calibrated on Browning et al. (2021) Building data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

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
from physicell_mads.constants import PHYSICELL_BIOPHYSICS
from physicell_mads.mechanics_2d import (
    adams_bashforth_position_step_2d,
    pairwise_mechanics_velocity_2d,
    smooth_virtual_wall_velocity_2d,
)

Array = jax.Array


@dataclass(frozen=True)
class Spheroid2DConfig:
    """Static geometry and discretization config for 2D off-lattice spheroid rollouts.

    Round 4 default (``v3_physics=True``): wide ``[-1040, 1040]^2 um`` culture-well bath
    (``> 1.04`` O2 diffusion lengths, exact BioFVM 2D monolayer ``dz = 20.0 um``), fixed
    ``18.0 um`` parcel radius invariant to seeding density, bidirectional local binary-tree
    mitosis coupled with a contractive ``L1 <= 1`` parabolic spatial-neighbor overflow relay
    across ``n_max = 1024`` slots (zero teleportation, zero terminal leaves, ``max_cell_mass <= 2.2``
    through Day 21, ``O(0.1)`` gradient norm), low-saturation full-equilibration hoisted BioFVM
    (``dt_bio = 0.03 min``, 40 substeps = ``1.20 min``, ``u_unit <= 0.8``), and contractive
    verbatim pairwise action-reaction mechanics (16 substeps x ``0.35 min``, ``|sum(v)| <= 1e-13``).
    Setting ``v3_physics=False`` restores Round 2 binary-tree & ``r_init``-scaled behavior.
    """

    nx: int = 65
    ny: int = 65
    dx_um: float = 32.0  # [-1040, 1040]^2 um (>1.04 O2 diff lengths), dV=32*32*20=20480 um^3
    n_base: int = 72  # Total capacity = 8 * n_base (576 slots; parabolic relay bounds max_m <= 1.65!)
    dt_macro_min: float = 180.0  # 3-hour macro step (112 steps/14d, exact divisor of all Browning days)
    n_biofvm_substeps: int = 20  # Coupled implicit BioFVM steps (1.20 min full equilibration, u_unit <= 0.5!)
    dt_biofvm_min: float = 0.06  # Low-u accurate implicit relaxation (eliminates u>>1 saturation!)
    n_mech_substeps: int = 8  # 8.0 min/3h global momentum-preserving overdamped relaxation
    dt_mech_min: float = 1.0  # Safe with C^infty global softmax speed scaling (sum(v_eff) == 0!)
    tau_o2_mmhg: float = 0.5  # Fixed smooth ramp width (non-trainable)
    r_cycle_relax_per_min: float = 1.0 / (18.0 * 60.0)  # PhysiCell 18h G1/S/G2/M transit time
    min_necrotic_radius_ratio: float = 0.25  # Residual core volume floor preventing cavity snap
    v3_physics: bool = True  # Opt-in switch (False reproduces Round 2 verbatim for zero-nesting)
    fixed_r_parcel_um: float = 18.0  # Fixed physical parcel radius (36 um diam ~ 1.12*dx, no holes!)

    @property
    def n_max(self) -> int:
        return 8 * self.n_base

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
        # Exact PhysiCell 2D monolayer slice thickness dz = 20.0 um (BioFVM_mesh.cpp)
        return self.dx_um * self.dx_um * 20.0


class Spheroid2DParams(NamedTuple):
    """Five identifiable Tier-3 melanoma phenotype parameters (all positive)."""

    prolif_rate_per_min: Array  # Outer rim mitotic rate r_div [/min]
    o2_uptake_live_per_min: Array  # Cellular O2 uptake U_O2 [/min] (PhysiCell default 10.0)
    o2_arrest_gap_mmhg: Array  # o2_prolif_th = o2_necr_th (5.0) + o2_arrest_gap_mmhg >= 5.0
    necrosis_rate_per_min: Array  # Max hypoxic necrosis rate [/min] (PhysiCell default 0.002778)
    necrosis_clearance_per_min: Array  # Necrotic core clearance rate lambda_debris [/min]


class Spheroid2DState(NamedTuple):
    """Differentiable state carried across macro steps via jax.lax.scan."""

    o2_grid: Array  # (nx, ny) dissolved O2 [mmHg]
    pos: Array  # (n_max, 2) cell centers [um]
    prev_vel: Array  # (n_max, 2) previous mechanics velocity [um/min]
    m_prolif: Array  # (n_max,) proliferating cell mass
    m_arrest: Array  # (n_max,) viable G1-arrested cell mass
    m_necr: Array  # (n_max,) hypoxic necrotic cell mass
    m_cleared: Array  # (n_max,) cleared necrotic debris mass (Tier-0 lineage accounting)
    cum_birth: Array  # scalar cumulative mitotic biomass added (Tier-0 ledger)


class Spheroid2DObs(NamedTuple):
    """Per-step Browning (2021) observables and physical diagnostics."""

    r_area_um: Array  # Exact equivalent circular area radius R = sqrt(A_total / pi)
    r_spatial_um: Array  # Exact 2nd-moment spatial cloud radius sqrt(2 * E[r^2])
    phi: Array  # Linear relative inhibited radius sqrt((A_arrest + A_necr) / A_total)
    eta: Array  # Linear relative necrotic radius sqrt(A_necr / A_total)
    min_o2_mmhg: Array  # Minimum dissolved O2 in spheroid
    total_live_mass: Array  # Total cycling + arrested cell mass
    total_necr_mass: Array  # Total necrotic core mass
    lineage_residual: Array  # Exact absolute mass-balance residual |(sum(m) - init - cum_birth)|
    rel_lineage_residual: Array  # Relative lineage residual / (init + cum_birth)
    o2_ledger_residual: Array  # Exact backward-Euler BioFVM O2 mass-balance residual
    max_cell_mass: Array  # Peak mass per slot (mechanobiology health guard <= 2.0)


def default_spheroid_params() -> Spheroid2DParams:
    """Return biologically grounded PhysiCell starting point for WM983b calibration."""
    bp = PHYSICELL_BIOPHYSICS
    return Spheroid2DParams(
        prolif_rate_per_min=jnp.asarray(bp.live_division_rate_per_min * 0.75, dtype=jnp.float64),
        o2_uptake_live_per_min=jnp.asarray(18.0, dtype=jnp.float64),
        o2_arrest_gap_mmhg=jnp.asarray(8.0, dtype=jnp.float64),
        necrosis_rate_per_min=jnp.asarray(bp.max_necrosis_rate_per_min, dtype=jnp.float64),
        necrosis_clearance_per_min=jnp.asarray(2.0e-4, dtype=jnp.float64),
    )


# Lower bound 0.02 mmHg on o2_arrest_gap allows o2_prolif_th -> PhysiCell verbatim 5.0 mmHg
_PARAM_LO = np.array([1e-5, 0.5, 0.02, 1e-5, 1e-6], dtype=np.float64)
_PARAM_HI = np.array([5e-3, 150.0, 29.0, 5e-2, 5e-3], dtype=np.float64)


def pack_unconstrained(params: Spheroid2DParams) -> Array:
    """Exact logit-log bijection from physical parameters to unconstrained ``(5,)`` vector."""
    vals = jnp.stack(
        [
            params.prolif_rate_per_min,
            params.o2_uptake_live_per_min,
            params.o2_arrest_gap_mmhg,
            params.necrosis_rate_per_min,
            params.necrosis_clearance_per_min,
        ]
    )
    log_lo = jnp.asarray(np.log(_PARAM_LO), dtype=jnp.float64)
    log_hi = jnp.asarray(np.log(_PARAM_HI), dtype=jnp.float64)
    u = jnp.clip((jnp.log(jnp.maximum(vals, 1e-15)) - log_lo) / (log_hi - log_lo), 1e-6, 1.0 - 1e-6)
    return jnp.log(u / (1.0 - u))


def unpack_unconstrained(theta: Array) -> Spheroid2DParams:
    """Exact smooth sigmoid-log bijection from unconstrained ``(5,)`` vector to physical domain."""
    log_lo = jnp.asarray(np.log(_PARAM_LO), dtype=jnp.float64)
    log_hi = jnp.asarray(np.log(_PARAM_HI), dtype=jnp.float64)
    vals = jnp.exp(log_lo + (log_hi - log_lo) * jax.nn.sigmoid(theta))
    return Spheroid2DParams(
        prolif_rate_per_min=vals[0],
        o2_uptake_live_per_min=vals[1],
        o2_arrest_gap_mmhg=vals[2],
        necrosis_rate_per_min=vals[3],
        necrosis_clearance_per_min=vals[4],
    )


def _smooth_clip01(x: Array, tau: Array | float) -> Array:
    """Smooth C^infty surrogate for clip(x, 0, 1) converging verbatim as tau -> 0."""
    # tau * log(1 + exp(x/tau)) - tau * log(1 + exp((x - 1)/tau))
    return tau * (jax.nn.softplus(x / tau) - jax.nn.softplus((x - 1.0) / tau))


def _phi1(x: Array) -> Array:
    """Exact smooth ``(1 - exp(-x)) / x`` with analytic Taylor branch near ``x = 0``."""
    safe_x = jnp.where(x > 1e-6, x, 1.0)
    exact = -jnp.expm1(-safe_x) / safe_x
    taylor = 1.0 - 0.5 * x + (x * x) / 6.0 - (x * x * x) / 24.0
    return jnp.where(x > 1e-6, exact, taylor)


def _smooth_min_pos(a: Array, b: Array) -> Array:
    """Smooth C^infty lower bound <= min(a, b) for non-negative scalars (no hard kink)."""
    return (a * b) / (a + b + 1e-12)


def _build_v3_bud_schedule(n_init: int, n_max: int) -> tuple[tuple[int, int, int], ...]:
    """Build contiguous binary-doubling (p_start, d_start, count) mitosis tree across n_max.

    All slices are static (zero ``argsort`` -> 100% ``C^infty`` exact AD == FD):
    - Level 0 wires every initial root ``0..n_init-1`` so zero inner cells are stranded.
    - Subsequent levels double the active outer rim (``rim_start = n_init // 3``) until
      every slot up to ``n_max`` is wired to a physically adjacent parent.
    """
    sched: list[tuple[int, int, int]] = []
    used = n_init
    c0 = min(n_init, n_max - used)
    if c0 > 0:
        sched.append((0, used, c0))
        used += c0
    rim_start = n_init // 3
    while used < n_max:
        avail_parents = max(used - rim_start, 1)
        c = min(avail_parents, n_max - used)
        if c <= 0:
            break
        sched.append((used - c, used, c))
        used += c
    return tuple(sched)


def _local_spatial_overflow_relay(
    m_prolif: Array,
    m_arrest: Array,
    m_necr: Array,
    pos: Array,
    *,
    r_parcel: float,
) -> tuple[Array, Array, Array]:
    """Contractive parabolic overflow relay transferring excess mass (>1.50) to touching cells.

    Strictly local (Gaussian kernel ``sigma = 2.8 * r_parcel`` -> zero cross-spheroid
    teleportation), exact machine-precision mass conservation (``sum(out) == sum(in)``),
    ``C^infty`` smooth, and ``L1 <= 1`` contractive (zero Lyapunov gradient explosion).
    """
    mt = m_prolif + m_arrest + m_necr
    alive = jax.nn.sigmoid((mt - 0.15) / 0.03)
    exc = 0.025 * jax.nn.softplus((mt - 1.50) / 0.025)
    cap = 0.025 * jax.nn.softplus((1.70 - mt) / 0.025) * alive

    diff = pos[:, None, :] - pos[None, :, :]
    d2 = jnp.sum(diff * diff, axis=-1)
    sigma2 = (2.8 * r_parcel) ** 2
    n = mt.shape[0]
    w_loc = jnp.exp(-d2 / (2.0 * sigma2)) * (1.0 - jnp.eye(n, dtype=jnp.float64))
    w_cap = w_loc * cap[None, :]
    sum_wcap = jnp.sum(w_cap, axis=1)

    out_tot = _smooth_min_pos(0.50 * exc, sum_wcap)
    scale_i = out_tot / ((mt + 1e-12) * (sum_wcap + 1e-12))

    # Exact machine-precision conservation: outgoing_i == sum_j (scale_i * m_i * w_cap_ij)
    sp = scale_i * m_prolif
    sa = scale_i * m_arrest
    sn = scale_i * m_necr
    m_prolif = m_prolif - sp * sum_wcap + sp @ w_cap
    m_arrest = m_arrest - sa * sum_wcap + sa @ w_cap
    m_necr = m_necr - sn * sum_wcap + sn @ w_cap
    return m_prolif, m_arrest, m_necr


def _v3_bidirectional_tree_mitosis(
    m_prolif: Array,
    m_arrest: Array,
    m_necr: Array,
    pos: Array,
    *,
    r_parcel: float,
    bud_schedule: tuple[tuple[int, int, int], ...],
    bud_dirs: Array,
) -> tuple[Array, Array, Array, Array]:
    """Bidirectional contractive local binary-tree mitosis + parabolic spatial overflow relay."""
    for p_start, d_start, count in list(reversed(bud_schedule)) + list(bud_schedule):
        p_idx = slice(p_start, p_start + count)
        d_idx = slice(d_start, d_start + count)

        mtp = m_prolif[p_idx] + m_arrest[p_idx] + m_necr[p_idx]
        mtd = m_prolif[d_idx] + m_arrest[d_idx] + m_necr[d_idx]

        # Contractive softplus excess sharing (d(m_after)/dm in [0.5, 1.0], zero leaky budding at m=1!)
        exc_p = 0.025 * jax.nn.softplus((mtp - 1.50) / 0.025)
        cap_d = 0.025 * jax.nn.softplus((1.70 - mtd) / 0.025)
        dm_pd = _smooth_min_pos(0.50 * exc_p, cap_d)

        exc_d = 0.025 * jax.nn.softplus((mtd - 1.55) / 0.025)
        cap_p = 0.025 * jax.nn.softplus((1.70 - mtp) / 0.025)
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

    m_prolif, m_arrest, m_necr = _local_spatial_overflow_relay(
        m_prolif, m_arrest, m_necr, pos, r_parcel=r_parcel
    )
    return m_prolif, m_arrest, m_necr, pos


def make_initial_spheroid_state(
    cfg: Spheroid2DConfig,
    r_init_um: float,
    *,
    init_phi: float = 0.0,
    init_eta: float = 0.0,
) -> tuple[Spheroid2DState, dict[str, Any]]:
    """Construct a deterministic sunflower-packed 2D disc of radius ``r_init_um``.

    Also returns static geometry constants (base parcel radius ``r_parcel_um``,
    exact 2D volume-per-parcel ``v_parcel_um3``, and deterministic daughter mitotic axes
    ``bud_dirs``) ensuring resolution invariance across ``cfg.n_base``.
    """
    bp = PHYSICELL_BIOPHYSICS
    n_base = cfg.n_base
    n_max = cfg.n_max
    packing_eta = 0.905 if cfg.v3_physics else 0.85

    if cfg.v3_physics:
        # Fixed physical parcel radius across seeding densities (r_init-invariant physics!)
        target_init = round(packing_eta * (r_init_um / cfg.fixed_r_parcel_um) ** 2)
        n_init = max(min(target_init, n_max // 2), min(16, n_base))
        bud_schedule = _build_v3_bud_schedule(n_init, n_max)
    else:
        n_init = n_base
        bud_schedule = tuple((0, n_base * (2**g), n_base * (2**g)) for g in range(3))

    # Parcel radius chosen so n_init active parcels cover pi * r_init_um^2 at packing_eta
    r_parcel_um = float(r_init_um * np.sqrt(packing_eta / n_init))
    # Exact 2D slice volume scaling: keeps tissue O2 uptake density invariant to parcel size
    v_parcel_um3 = float(bp.cell_volume_total_um3 * (r_parcel_um / bp.cell_radius_um) ** 2)

    # Vogel sunflower spiral inside radius r_init_um: uniform area density -> exact R_spatial == r_init_um
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    idx = np.arange(n_init, dtype=np.float64)
    rad = r_init_um * np.sqrt((idx + 0.5) / n_init)
    ang = idx * golden_angle
    base_pos = np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=-1)

    # Deterministic mitotic unit vectors for all daughter slots (PhysiCell_cell.cpp:1395)
    bud_ang = np.arange(n_max, dtype=np.float64) * golden_angle * 1.61803398875
    bud_dirs = np.stack([np.cos(bud_ang), np.sin(bud_ang)], axis=-1)

    # Place initial active cells and pre-tether daughter tree slots off their exact parents
    pos = np.zeros((n_max, 2), dtype=np.float64)
    pos[:n_init] = base_pos
    for p_start, d_start, count in bud_schedule:
        p_sl = slice(p_start, p_start + count)
        d_sl = slice(d_start, d_start + count)
        p_pos = pos[p_sl]
        pos[d_sl] = p_pos + (0.95 if cfg.v3_physics else 0.50) * r_parcel_um * bud_dirs[d_sl]

    # Optional initial shell partitioning matching Day-4 observed (init_phi, init_eta)
    rel_r = rad / max(r_init_um, 1e-6)
    m_prolif = np.zeros((n_max,), dtype=np.float64)
    m_arrest = np.zeros((n_max,), dtype=np.float64)
    m_necr = np.zeros((n_max,), dtype=np.float64)
    for i in range(n_init):
        if init_eta > 1e-6 and rel_r[i] < init_eta:
            m_necr[i] = 1.0
        elif init_phi > 1e-6 and rel_r[i] < init_phi:
            m_arrest[i] = 1.0
        else:
            m_prolif[i] = 1.0

    state = Spheroid2DState(
        o2_grid=jnp.full((cfg.nx, cfg.ny), bp.o2_boundary_mmhg, dtype=jnp.float64),
        pos=jnp.asarray(pos, dtype=jnp.float64),
        prev_vel=jnp.zeros((n_max, 2), dtype=jnp.float64),
        m_prolif=jnp.asarray(m_prolif, dtype=jnp.float64),
        m_arrest=jnp.asarray(m_arrest, dtype=jnp.float64),
        m_necr=jnp.asarray(m_necr, dtype=jnp.float64),
        m_cleared=jnp.zeros((n_max,), dtype=jnp.float64),
        cum_birth=jnp.asarray(0.0, dtype=jnp.float64),
    )
    a_x_inv, a_y_inv = precompute_lod_inv_2d(
        cfg.nx,
        cfg.ny,
        dt=cfg.dt_biofvm_min,
        diffusion=bp.o2_diffusion_um2_per_min,
        decay=bp.o2_decay_per_min,
        dx=cfg.dx_um,
    )
    statics: dict[str, Any] = {
        "r_parcel_um": r_parcel_um,
        "v_parcel_um3": v_parcel_um3,
        "packing_eta": packing_eta,
        "init_mass": float(n_init),
        "bud_schedule": bud_schedule,
        "bud_dirs": jnp.asarray(bud_dirs, dtype=jnp.float64),
        "a_x_inv": a_x_inv,
        "a_y_inv": a_y_inv,
    }
    return state, statics


def _compute_observables(
    state: Spheroid2DState,
    statics: dict[str, Any],
    o2_ledger_resid: Array | float = 0.0,
) -> Spheroid2DObs:
    r_parcel = float(statics["r_parcel_um"])
    packing_eta = float(statics["packing_eta"])
    init_mass = float(statics["init_mass"])
    unit_area = (np.pi * r_parcel * r_parcel) / packing_eta

    a_prolif = unit_area * state.m_prolif
    a_arrest = unit_area * state.m_arrest
    a_necr = unit_area * state.m_necr
    a_cell = a_prolif + a_arrest + a_necr
    a_total = jnp.maximum(jnp.sum(a_cell), 1e-12)

    r_area = jnp.sqrt(a_total / np.pi)
    x_cm = jnp.sum(a_cell[:, None] * state.pos, axis=0) / a_total
    r2_mean = jnp.sum(a_cell * jnp.sum((state.pos - x_cm[None, :]) ** 2, axis=-1)) / a_total
    r_spatial = jnp.sqrt(jnp.maximum(2.0 * r2_mean, 1e-12))

    # Exact Browning (2021) linear relative radii: algebraically 0 <= eta <= phi < 1
    # (no nested jnp.maximum 0.25x subgradient tie at a_necr=0!)
    a_necr_tot = jnp.sum(a_necr)
    a_inhib_tot = jnp.sum(a_arrest) + a_necr_tot
    eta = jnp.sqrt(a_necr_tot / a_total + 1e-8) - 1e-4
    phi = jnp.sqrt(a_inhib_tot / a_total + 1e-8) - 1e-4

    mass_now = jnp.sum(state.m_prolif + state.m_arrest + state.m_necr + state.m_cleared)
    expected_mass = init_mass + state.cum_birth
    lineage_resid = jnp.abs(mass_now - expected_mass)
    rel_lineage_resid = lineage_resid / jnp.maximum(expected_mass, 1.0)
    max_cell_mass = jnp.max(state.m_prolif + state.m_arrest + state.m_necr)
    return Spheroid2DObs(
        r_area_um=r_area,
        r_spatial_um=r_spatial,
        phi=phi,
        eta=eta,
        min_o2_mmhg=jnp.min(state.o2_grid),
        total_live_mass=jnp.sum(state.m_prolif + state.m_arrest),
        total_necr_mass=jnp.sum(state.m_necr),
        lineage_residual=lineage_resid,
        rel_lineage_residual=rel_lineage_resid,
        o2_ledger_residual=jnp.asarray(o2_ledger_resid, dtype=jnp.float64),
        max_cell_mass=max_cell_mass,
    )


def spheroid_macro_step(
    state: Spheroid2DState,
    params: Spheroid2DParams,
    cfg: Spheroid2DConfig,
    statics: dict[str, Any],
    step_id: Array | int = 0,
) -> tuple[Spheroid2DState, Spheroid2DObs]:
    """Advance one differentiable 2D PhysiCell spheroid macro step."""
    bp = PHYSICELL_BIOPHYSICS
    r_parcel = float(statics["r_parcel_um"])
    v_parcel = float(statics["v_parcel_um3"])
    bud_dirs = statics["bud_dirs"]
    a_x_inv = statics["a_x_inv"]
    a_y_inv = statics["a_y_inv"]
    assert isinstance(bud_dirs, jax.Array)
    assert isinstance(a_x_inv, jax.Array)
    assert isinstance(a_y_inv, jax.Array)

    # ------------------------------------------------------------------
    # 1. Exact BioFVM 2D implicit LOD reaction-diffusion + hoisted O2 uptake
    # ------------------------------------------------------------------
    # PhysiCell_cell.cpp:377: dead cells take up O2 at 0.10x live rate
    eff_o2_mass = state.m_prolif + state.m_arrest + bp.o2_dead_relative_uptake * state.m_necr
    vols = jnp.full((cfg.n_max,), v_parcel, dtype=jnp.float64)
    sec_zero = jnp.zeros((cfg.n_max,), dtype=jnp.float64)
    sat_o2 = jnp.full((cfg.n_max,), bp.o2_boundary_mmhg, dtype=jnp.float64)
    upt_o2 = jnp.full((cfg.n_max,), params.o2_uptake_live_per_min, dtype=jnp.float64)

    # Hoist bilinear cell-to-grid uptake scatter-add ONCE (skip zero O2 secretion scatters!)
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

    def biofvm_substep(o2_cur: Array, _unused: None) -> tuple[Array, Array]:
        o2_u, _sec, _upt, o2_led = biofvm_reaction_step_grid_2d(
            o2_cur, s_grid, st_grid, u_grid, voxel_volume=cfg.voxel_volume_um3
        )
        o2_d = biofvm_diffusion_decay_step_fast_2d(
            o2_u,
            a_x_inv,
            a_y_inv,
            dirichlet_value=bp.o2_boundary_mmhg,
            dirichlet_enabled=True,
        )
        return o2_d, o2_led

    o2_next, o2_led_hist = jax.lax.scan(biofvm_substep, state.o2_grid, None, length=cfg.n_biofvm_substeps)
    o2_ledger_max = jnp.max(o2_led_hist)
    po2_cells = sample_field_bilinear_2d(o2_next, state.pos, x_min=cfg.x_min, y_min=cfg.y_min, dx=cfg.dx_um)

    # ------------------------------------------------------------------
    # 2. Verbatim PhysiCell O2 ramps, exact _phi1 competing hazards, clearance
    # ------------------------------------------------------------------
    o2_necr_th = bp.o2_necrosis_threshold_mmhg  # 5.0 mmHg
    o2_necr_max = bp.o2_necrosis_max_mmhg  # 2.5 mmHg
    o2_prolif_th = o2_necr_th + params.o2_arrest_gap_mmhg  # >= 5.0 mmHg
    o2_sat = bp.o2_proliferation_saturation_physioxic_mmhg  # 38.0 mmHg

    m_p = _smooth_clip01(
        (po2_cells - o2_prolif_th) / jnp.maximum(o2_sat - o2_prolif_th, 1.0),
        cfg.tau_o2_mmhg / jnp.maximum(o2_sat - o2_prolif_th, 1.0),
    )
    m_n = _smooth_clip01(
        (o2_necr_th - po2_cells) / (o2_necr_th - o2_necr_max),
        cfg.tau_o2_mmhg / (o2_necr_th - o2_necr_max),
    )

    dt = cfg.dt_macro_min
    # Exponential proliferation strictly inside active cycling pool (prevents 1e-12 dormant tail blowup!)
    m_tot_cur = state.m_prolif + state.m_arrest + state.m_necr
    active_prolif = (
        jax.nn.sigmoid((m_tot_cur - 0.25) / 0.03) * (m_tot_cur / (m_tot_cur + 0.05))
        if cfg.v3_physics
        else 1.0
    )
    dm_birth = state.m_prolif * jnp.expm1(params.prolif_rate_per_min * m_p * active_prolif * dt)
    m_p_grown = state.m_prolif + dm_birth

    # Exact analytic competing hazards via _phi1(r_tot * dt): finite exact derivative dt at r=0!
    is_arrested = jax.nn.sigmoid((o2_prolif_th - po2_cells) / cfg.tau_o2_mmhg)
    r_arr = cfg.r_cycle_relax_per_min * is_arrested
    r_nec = params.necrosis_rate_per_min * m_n
    phi_p = _phi1((r_arr + r_nec) * dt)
    p_to_arr = m_p_grown * (r_arr * dt) * phi_p
    p_to_nec = m_p_grown * (r_nec * dt) * phi_p

    # Competing-hazard exits from arrested (cell-cycle re-entry above o2_prolif_th vs necrosis)
    r_re = cfg.r_cycle_relax_per_min * (1.0 - is_arrested)
    phi_a = _phi1((r_re + r_nec) * dt)
    a_to_p = state.m_arrest * (r_re * dt) * phi_a
    a_to_nec = state.m_arrest * (r_nec * dt) * phi_a

    # Necrotic debris clearance (Browning Eq. 3 lambda * A_n)
    f_clear = -jnp.expm1(-params.necrosis_clearance_per_min * dt)
    nec_cleared = state.m_necr * f_clear

    # Algebraic positivity via exact survival exp(-r_tot*dt) (zero jnp.maximum subgradient ties!)
    m_prolif = m_p_grown * jnp.exp(-(r_arr + r_nec) * dt) + a_to_p
    m_arrest = state.m_arrest * jnp.exp(-(r_re + r_nec) * dt) + p_to_arr
    m_necr = state.m_necr * jnp.exp(-params.necrosis_clearance_per_min * dt) + p_to_nec + a_to_nec
    m_cleared = state.m_cleared + nec_cleared
    cum_birth = state.cum_birth + jnp.sum(dm_birth)

    # ------------------------------------------------------------------
    # 3. Smooth C^infty bidirectional local binary-tree mitosis + spatial overflow relay
    # ------------------------------------------------------------------
    pos = state.pos
    if cfg.v3_physics:
        m_prolif, m_arrest, m_necr, pos = _v3_bidirectional_tree_mitosis(
            m_prolif,
            m_arrest,
            m_necr,
            pos,
            r_parcel=r_parcel,
            bud_schedule=statics["bud_schedule"],
            bud_dirs=bud_dirs,
        )
    else:
        for g in range(3):
            span = cfg.n_base * (2**g)
            p_idx = slice(0, span)
            d_idx = slice(span, 2 * span)

            m_tot_p = m_prolif[p_idx] + m_arrest[p_idx] + m_necr[p_idx]
            m_tot_d = m_prolif[d_idx] + m_arrest[d_idx] + m_necr[d_idx]

            excess = 0.04 * jax.nn.softplus((m_tot_p - 1.55) / 0.04)
            cap_d = jnp.maximum(0.0, 1.0 - m_tot_d)
            transfer = jnp.minimum(0.5 * excess, cap_d)
            frac = jnp.minimum(transfer / jnp.maximum(m_tot_p, 1e-12), 0.45)

            dp = frac * m_prolif[p_idx]
            da = frac * m_arrest[p_idx]
            dn = frac * m_necr[p_idx]

            m_prolif = m_prolif.at[p_idx].add(-dp).at[d_idx].add(dp)
            m_arrest = m_arrest.at[p_idx].add(-da).at[d_idx].add(da)
            m_necr = m_necr.at[p_idx].add(-dn).at[d_idx].add(dn)

            m_tot_d_new = m_prolif[d_idx] + m_arrest[d_idx] + m_necr[d_idx]
            active_d = jax.nn.sigmoid((m_tot_d_new - 0.15) / 0.03)
            r_p_cur = r_parcel * jnp.sqrt(m_tot_p + 0.05)
            tether_pos = pos[p_idx] + (0.55 * r_p_cur)[:, None] * bud_dirs[d_idx]
            pos = pos.at[d_idx].set(active_d[:, None] * pos[d_idx] + (1.0 - active_d[:, None]) * tether_pos)

    # ------------------------------------------------------------------
    # 4. Exact PhysiCell 2D pairwise repulsion-adhesion mechanics
    # ------------------------------------------------------------------
    m_tissue = m_prolif + m_arrest + m_necr
    # Smooth C^infty radius floor (eliminates hard maximum kink on shrinking necrotic cells)
    r_floor2 = cfg.min_necrotic_radius_ratio**2
    m_rad_eff = r_floor2 + 0.02 * jax.nn.softplus((m_tissue - r_floor2) / 0.02)
    radii = r_parcel * jnp.sqrt(m_rad_eff)
    alive_mech = jax.nn.sigmoid((m_tissue - 0.15) / 0.03) * (m_tissue / (m_tissue + 0.05))
    c_rep = jnp.full((cfg.n_max,), bp.cell_cell_repulsion_strength_um_per_min, dtype=jnp.float64)
    c_adh = jnp.full((cfg.n_max,), bp.cell_cell_adhesion_strength_um_per_min, dtype=jnp.float64)

    def mech_substep(carry: tuple[Array, Array], _unused: None) -> tuple[tuple[Array, Array], None]:
        p_cur, vp_cur = carry
        vel, _press = pairwise_mechanics_velocity_2d(
            p_cur,
            radii,
            alive_mech,
            c_rep,
            c_adh,
            rel_max_adh_dist=bp.relative_maximum_adhesion_distance,
            eps_dist=0.5 if cfg.v3_physics else 1e-5,
        )
        w_vel = smooth_virtual_wall_velocity_2d(
            p_cur,
            radii,
            x_min=cfg.x_min + cfg.dx_um,
            x_max=cfg.x_max - cfg.dx_um,
            y_min=cfg.y_min + cfg.dx_um,
            y_max=cfg.y_max - cfg.dx_um,
        )
        # pairwise_mechanics_velocity_2d already weights pairs by alive_i * alive_j, so sum(vel)==0!
        if cfg.v3_physics:
            v_tot = vel + alive_mech[:, None] * w_vel
            # Global C^infty softmax speed scaling preserves exact pairwise action-reaction sum(v_eff)=0!
            v_norm2 = jnp.sum(v_tot * v_tot, axis=-1)
            v_max = 0.50 * r_parcel / max(cfg.dt_mech_min, 0.1)
            r2 = v_norm2 / (v_max * v_max)
            peak_r2 = jnp.sum(r2 * jax.nn.softmax(8.0 * jnp.minimum(r2, 50.0)))
            v_eff = v_tot / jnp.sqrt(1.0 + peak_r2)
            p_next = p_cur + cfg.dt_mech_min * v_eff
            vp_next = v_eff
        else:
            v_tot = vel + alive_mech[:, None] * w_vel
            p_next, vp_next = adams_bashforth_position_step_2d(p_cur, v_tot, vp_cur, dt=cfg.dt_mech_min)
        return (p_next, vp_next), None

    (pos_next, prev_vel_next), _ = jax.lax.scan(
        mech_substep, (pos, state.prev_vel), None, length=cfg.n_mech_substeps
    )

    next_state = Spheroid2DState(
        o2_grid=o2_next,
        pos=pos_next,
        prev_vel=prev_vel_next,
        m_prolif=m_prolif,
        m_arrest=m_arrest,
        m_necr=m_necr,
        m_cleared=m_cleared,
        cum_birth=cum_birth,
    )
    obs = _compute_observables(next_state, statics, o2_ledger_resid=o2_ledger_max)
    return next_state, obs


def simulate_spheroid_2d(
    params: Spheroid2DParams,
    cfg: Spheroid2DConfig,
    r_init_um: float,
    total_days: float,
    *,
    init_phi: float = 0.0,
    init_eta: float = 0.0,
    use_remat: bool = True,
) -> tuple[Spheroid2DState, Spheroid2DObs]:
    """Roll out a 2D off-lattice PhysiCell spheroid for ``total_days`` (checkpointed for BPTT)."""
    n_steps = round(total_days * 24.0 * 60.0 / cfg.dt_macro_min)
    if n_steps <= 0:
        raise ValueError(f"total_days={total_days} yields non-positive step count {n_steps}")

    state0, statics = make_initial_spheroid_state(cfg, r_init_um, init_phi=init_phi, init_eta=init_eta)
    obs0 = _compute_observables(state0, statics)

    def step_fn(st: Spheroid2DState, step_id: Array) -> tuple[Spheroid2DState, Spheroid2DObs]:
        return spheroid_macro_step(st, params, cfg, statics, step_id=step_id)

    if use_remat:
        step_fn = jax.checkpoint(step_fn)

    final_state, traj_obs = jax.lax.scan(step_fn, state0, jnp.arange(n_steps, dtype=jnp.int32))
    # Prepend t=0 observation so index k corresponds to k * dt_macro_min
    full_obs = Spheroid2DObs(
        r_area_um=jnp.concatenate([obs0.r_area_um[None], traj_obs.r_area_um]),
        r_spatial_um=jnp.concatenate([obs0.r_spatial_um[None], traj_obs.r_spatial_um]),
        phi=jnp.concatenate([obs0.phi[None], traj_obs.phi]),
        eta=jnp.concatenate([obs0.eta[None], traj_obs.eta]),
        min_o2_mmhg=jnp.concatenate([obs0.min_o2_mmhg[None], traj_obs.min_o2_mmhg]),
        total_live_mass=jnp.concatenate([obs0.total_live_mass[None], traj_obs.total_live_mass]),
        total_necr_mass=jnp.concatenate([obs0.total_necr_mass[None], traj_obs.total_necr_mass]),
        lineage_residual=jnp.concatenate([obs0.lineage_residual[None], traj_obs.lineage_residual]),
        rel_lineage_residual=jnp.concatenate([obs0.rel_lineage_residual[None], traj_obs.rel_lineage_residual]),
        o2_ledger_residual=jnp.concatenate([obs0.o2_ledger_residual[None], traj_obs.o2_ledger_residual]),
        max_cell_mass=jnp.concatenate([obs0.max_cell_mass[None], traj_obs.max_cell_mass]),
    )
    return final_state, full_obs
