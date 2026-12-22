"""Pure-JAX float64 2D PhysiCell cell-cell mechanics, springs, virtual walls, and integrator.

Ports ``core/PhysiCell_cell.cpp:846-893,962-1070`` and ``core/PhysiCell_standard_models.cpp:688-711``
with safe-sqrt reverse-mode differentiation guards so ``jax.grad`` stays strictly finite at
zero distance and on masked/padded slots.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

Array = jax.Array


def _check_finite(name: str, x: Array) -> None:
    if not bool(jnp.all(jnp.isfinite(x))):
        raise ValueError(f"{name} contains non-finite (NaN or Inf) values")


def relative_equilibrium_distance(
    c_adh: Array | float,
    c_rep: Array | float,
    rel_max_adh_dist: float = 1.25,
) -> Array:
    """Analytical PhysiCell equilibrium center-to-center distance in units of cell radius R_0.

    Matches ``core/PhysiCell_phenotype.cpp:752-768``:
        ``s_rel = 2 * (1 - sqrt(c_adh / c_rep)) / (1 - sqrt(c_adh / c_rep) / f)``
    At PhysiCell defaults (0.4, 10.0, 1.25), returns ``1.6 / 0.84 = 1.9047619047619047``.
    """
    # Double-where safe-sqrt: bit-exact for c_adh > 0, strictly finite grad at c_adh == 0
    ratio = jnp.maximum(c_adh, 0.0) / jnp.maximum(c_rep, 1e-30)
    pos_mask = ratio > 0.0
    ratio_sqrt = jnp.where(pos_mask, jnp.sqrt(jnp.where(pos_mask, ratio, 1.0)), 0.0)
    return 2.0 * (1.0 - ratio_sqrt) / jnp.maximum(1.0 - ratio_sqrt / rel_max_adh_dist, 1e-12)


def pairwise_mechanics_velocity_2d(
    positions: Array,
    radii: Array,
    alive_weights: Array,
    c_rep: Array,
    c_adh: Array,
    rel_max_adh_dist: Array | float = 1.25,
    eps_dist: float = 1e-5,
) -> tuple[Array, Array]:
    """Compute PhysiCell pairwise repulsion + adhesion velocity ``(N, 2)`` and simple pressure ``(N,)``.

    Matches ``core/PhysiCell_cell.cpp:962-1070`` verbatim on active cells while using safe-sqrt
    on diagonal/zero-distance pairs so reverse-mode ``jax.grad`` never emits ``NaN``.
    """
    n = positions.shape[0]
    # d_ij = x_i - x_j, shape (N, N, 2)
    diff = positions[:, None, :] - positions[None, :, :]
    d2 = jnp.sum(diff * diff, axis=-1)

    off_diag = ~jnp.eye(n, dtype=jnp.bool_)
    pair_weight = alive_weights[:, None] * alive_weights[None, :] * off_diag.astype(positions.dtype)

    # Safe sqrt: substitute 1.0 on diagonal so d(sqrt(0))/dx never produces NaN in reverse mode
    safe_d2 = jnp.where(off_diag, d2, 1.0)
    r_raw = jnp.sqrt(safe_d2 + eps_dist * eps_dist)
    r = jnp.maximum(r_raw, eps_dist)

    r_sum = radii[:, None] + radii[None, :]
    f_arr = jnp.broadcast_to(jnp.asarray(rel_max_adh_dist, dtype=positions.dtype), (n,))
    r_adh = f_arr[:, None] * radii[:, None] + f_arr[None, :] * radii[None, :]

    # Repulsion: sqrt(c_rep_i * c_rep_j) * max(0, 1 - r / R)^2
    c_rep_eff = jnp.sqrt(jnp.maximum(c_rep[:, None] * c_rep[None, :], 0.0) + 1e-30) - jnp.sqrt(1e-30)
    rep_term = jnp.maximum(0.0, 1.0 - r / jnp.maximum(r_sum, 1e-12))
    rep_sq = rep_term * rep_term
    f_r = c_rep_eff * rep_sq

    # Adhesion: sqrt(c_adh_i * c_adh_j) * max(0, 1 - r / R_A)^2
    c_adh_eff = jnp.sqrt(jnp.maximum(c_adh[:, None] * c_adh[None, :], 0.0) + 1e-30) - jnp.sqrt(1e-30)
    adh_term = jnp.maximum(0.0, 1.0 - r / jnp.maximum(r_adh, 1e-12))
    f_a = c_adh_eff * (adh_term * adh_term)

    # Net radial force / r, masked strictly by off-diagonal active pair weight
    scalar = pair_weight * (f_r - f_a) / r
    vel = jnp.sum(scalar[:, :, None] * diff, axis=1)

    # PhysiCell_cell.cpp:974,1013 simple_pressure normalization constant
    simple_pressure = jnp.sum(pair_weight * rep_sq, axis=1) / 0.027288820670331
    return vel, simple_pressure


def elastic_docking_velocity_2d(
    tumour_pos: Array,
    immune_pos: Array,
    attachment_weights: Array,
    elastic_coeff: Array | float = 0.01,
) -> tuple[Array, Array]:
    """Symmetric Hookean elastic docking force between immune cells ``(M, 2)`` and tumour ``(N, 2)``.

    Matches ``cancer_immune_2D.cpp:607-623`` (``v_acting += 0.01 * (x_attached - x_acting)``).
    ``attachment_weights`` has shape ``(M, N)`` in ``[0, 1]``. Satisfies exact action-reaction:
    ``sum(v_immune) + sum(v_tumour) == 0``.
    """
    # diff_mn = x_tumour[n] - x_immune[m], shape (M, N, 2)
    diff = tumour_pos[None, :, :] - immune_pos[:, None, :]
    weighted = elastic_coeff * attachment_weights[:, :, None] * diff
    v_immune = jnp.sum(weighted, axis=1)
    v_tumour = -jnp.sum(weighted, axis=0)
    return v_tumour, v_immune


def smooth_virtual_wall_velocity_2d(
    positions: Array,
    radii: Array,
    *,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    wall_repulsion: float = 100.0,
) -> Array:
    """Smooth per-face virtual domain wall avoiding diagonal normal discontinuities.

    Each face contributes ``wall_repulsion * max(0, 1 - d_face / R)^2`` along the inward normal,
    matching ``PhysiCell_standard_models.cpp:688-711`` away from corners while staying C^1 across
    domain diagonals.
    """
    r_safe = jnp.maximum(radii, 1e-12)
    d_left = positions[:, 0] - x_min
    d_right = x_max - positions[:, 0]
    d_bot = positions[:, 1] - y_min
    d_top = y_max - positions[:, 1]

    f_left = wall_repulsion * jnp.square(jnp.maximum(0.0, 1.0 - d_left / r_safe))
    f_right = wall_repulsion * jnp.square(jnp.maximum(0.0, 1.0 - d_right / r_safe))
    f_bot = wall_repulsion * jnp.square(jnp.maximum(0.0, 1.0 - d_bot / r_safe))
    f_top = wall_repulsion * jnp.square(jnp.maximum(0.0, 1.0 - d_top / r_safe))

    return jnp.stack([f_left - f_right, f_bot - f_top], axis=-1)


def adams_bashforth_position_step_2d(
    positions: Array,
    velocity: Array,
    prev_velocity: Array,
    dt: float,
) -> tuple[Array, Array]:
    """2nd-order Adams-Bashforth update matching ``core/PhysiCell_cell.cpp:854-879``."""
    next_positions = positions + (1.5 * dt) * velocity - (0.5 * dt) * prev_velocity
    return next_positions, velocity


def audit_action_reaction_2d(
    positions: Array,
    radii: Array,
    alive_weights: Array,
    c_rep: Array,
    c_adh: Array,
) -> float:
    """Verify exact Tier-0 pairwise momentum conservation ``||sum_i v_i|| == 0``; refuse NaNs."""
    _check_finite("positions", positions)
    _check_finite("radii", radii)
    _check_finite("alive_weights", alive_weights)
    vel, pressure = pairwise_mechanics_velocity_2d(positions, radii, alive_weights, c_rep, c_adh)
    _check_finite("vel", vel)
    _check_finite("pressure", pressure)
    return float(jnp.linalg.norm(jnp.sum(vel, axis=0)))
