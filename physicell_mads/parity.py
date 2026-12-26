"""Forward trajectory parity verifier against compiled C++ MathCancer/PhysiCell (v1.14.2).

Compares exact float64 outputs of ``parity/cpp_parity_driver`` against
``physicell_mads.biofvm_2d`` (nearest-voxel BioFVM mode) and
``physicell_mads.mechanics_2d`` across 100 diffusion steps and 200 mechanics steps.
Refuses NaN/Inf loudly and raises ``AssertionError`` if any parity tolerance is exceeded.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from physicell_mads.biofvm_2d import (
    biofvm_diffusion_decay_step_2d,
    cell_secretion_uptake_step_2d,
    compute_gradients_2d,
)
from physicell_mads.mechanics_2d import (
    adams_bashforth_position_step_2d,
    pairwise_mechanics_velocity_2d,
)


def _assert_finite_array(name: str, arr: np.ndarray) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Parity input/output '{name}' contains NaN or Inf")


def _max_abs_and_rel(actual: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    _assert_finite_array("actual", actual)
    _assert_finite_array("ref", ref)
    diff = np.abs(actual - ref)
    max_abs = float(np.max(diff))
    denom = np.maximum(1.0, np.abs(ref))
    max_rel = float(np.max(diff / denom))
    return max_abs, max_rel


def verify_cpp_parity(
    cpp_json_path: str | Path,
    *,
    biofvm_tol: float = 1e-11,
    mechanics_tol_um: float = 1e-9,
    velocity_tol_um_per_min: float = 1e-9,
    pressure_tol: float = 1e-9,
    eps_dist: float = 1e-5,
) -> dict[str, Any]:
    """Compare JAX kernels against C++ PhysiCell/BioFVM reference JSON and return metrics."""
    jax.config.update("jax_enable_x64", True)
    data = json.loads(Path(cpp_json_path).read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # 1. BioFVM 2D parity (100 steps, dt=0.01, nearest-voxel BioFVM mode)
    # ------------------------------------------------------------------
    b = data["biofvm_2d"]
    nx, ny = int(b["nx"]), int(b["ny"])
    dx = float(b["dx"])
    x_min, y_min = float(b["x_min"]), float(b["y_min"])
    dt_diff = float(b["dt"])
    n_diff_steps = int(b["steps"])
    voxel_vol = float(b["voxel_volume"])

    agent_pos = jnp.array(
        [[-40.0, -20.0], [0.0, 0.0], [40.0, 20.0], [-20.0, 60.0], [60.0, -40.0]],
        dtype=jnp.float64,
    )
    vols = jnp.full((5,), 2494.0, dtype=jnp.float64)
    alive = jnp.ones((5,), dtype=jnp.float64)
    o2_upt = jnp.array([10.0, 10.0, 1.0, 10.0, 1.0], dtype=jnp.float64)
    o2_sec = jnp.zeros((5,), dtype=jnp.float64)
    o2_sat = jnp.full((5,), 38.0, dtype=jnp.float64)
    chem_sec = jnp.array([10.0, 10.0, 0.0, 10.0, 0.0], dtype=jnp.float64)
    chem_upt = jnp.zeros((5,), dtype=jnp.float64)
    chem_sat = jnp.ones((5,), dtype=jnp.float64)

    def biofvm_step(carry: tuple[jax.Array, jax.Array], _unused: None):
        o2, chem = carry
        o2, _sec_o2, _upt_o2 = cell_secretion_uptake_step_2d(
            o2,
            agent_pos,
            vols,
            alive,
            o2_sec,
            o2_sat,
            o2_upt,
            dt=dt_diff,
            x_min=x_min,
            y_min=y_min,
            dx=dx,
            voxel_volume=voxel_vol,
            bilinear=False,
        )
        o2 = biofvm_diffusion_decay_step_2d(
            o2,
            dt=dt_diff,
            diffusion=100000.0,
            decay=0.1,
            dx=dx,
            dirichlet_value=38.0,
            dirichlet_enabled=True,
        )
        chem, _sec_c, _upt_c = cell_secretion_uptake_step_2d(
            chem,
            agent_pos,
            vols,
            alive,
            chem_sec,
            chem_sat,
            chem_upt,
            dt=dt_diff,
            x_min=x_min,
            y_min=y_min,
            dx=dx,
            voxel_volume=voxel_vol,
            bilinear=False,
        )
        chem = biofvm_diffusion_decay_step_2d(
            chem,
            dt=dt_diff,
            diffusion=1000.0,
            decay=0.016,
            dx=dx,
            dirichlet_value=0.0,
            dirichlet_enabled=False,
        )
        return (o2, chem), None

    o2_0 = jnp.full((nx, ny), 38.0, dtype=jnp.float64)
    chem_0 = jnp.zeros((nx, ny), dtype=jnp.float64)
    (o2_f, chem_f), _ = jax.jit(
        lambda init: jax.lax.scan(biofvm_step, init, None, length=n_diff_steps)
    )((o2_0, chem_0))
    go2_x, go2_y = compute_gradients_2d(o2_f, dx=dx)
    gch_x, gch_y = compute_gradients_2d(chem_f, dx=dx)

    bio_metrics: dict[str, dict[str, float]] = {}
    for key, arr in (
        ("oxygen", np.asarray(o2_f)),
        ("chemokine", np.asarray(chem_f)),
        ("grad_oxygen_x", np.asarray(go2_x)),
        ("grad_oxygen_y", np.asarray(go2_y)),
        ("grad_chemokine_x", np.asarray(gch_x)),
        ("grad_chemokine_y", np.asarray(gch_y)),
    ):
        ref = np.asarray(b[key], dtype=np.float64)
        ma, mr = _max_abs_and_rel(arr, ref)
        bio_metrics[key] = {"max_abs": ma, "max_rel": mr}

    # ------------------------------------------------------------------
    # 2. PhysiCell 2D mechanics parity (200 steps, dt=0.1, 12 cells)
    # ------------------------------------------------------------------
    m = data["mechanics_2d"]
    dt_mech = float(m["dt"])
    n_mech_steps = int(m["steps"])
    pos_0 = jnp.asarray(m["init_pos"], dtype=jnp.float64)
    radii = jnp.asarray(m["init_radii"], dtype=jnp.float64)
    c_rep = jnp.asarray(m["init_c_rep"], dtype=jnp.float64)
    c_adh = jnp.asarray(m["init_c_adh"], dtype=jnp.float64)
    alive_m = jnp.ones((pos_0.shape[0],), dtype=jnp.float64)
    vprev_0 = jnp.zeros_like(pos_0)

    def mech_step(carry: tuple[jax.Array, jax.Array, jax.Array], _unused: None):
        pos, vprev, _press_prev = carry
        vel, press = pairwise_mechanics_velocity_2d(
            pos, radii, alive_m, c_rep, c_adh, rel_max_adh_dist=1.25, eps_dist=eps_dist
        )
        pos_next, vprev_next = adams_bashforth_position_step_2d(pos, vel, vprev, dt=dt_mech)
        return (pos_next, vprev_next, press), None

    (pos_f, vprev_f, press_f), _ = jax.jit(
        lambda init: jax.lax.scan(mech_step, init, None, length=n_mech_steps)
    )((pos_0, vprev_0, jnp.zeros((pos_0.shape[0],), dtype=jnp.float64)))

    pos_abs, pos_rel = _max_abs_and_rel(np.asarray(pos_f), np.asarray(m["final_pos"], dtype=np.float64))
    vel_abs, vel_rel = _max_abs_and_rel(
        np.asarray(vprev_f), np.asarray(m["final_prev_vel"], dtype=np.float64)
    )
    pr_abs, pr_rel = _max_abs_and_rel(
        np.asarray(press_f), np.asarray(m["final_pressure"], dtype=np.float64)
    )

    mech_metrics = {
        "final_pos_um": {"max_abs": pos_abs, "max_rel": pos_rel},
        "final_prev_vel_um_per_min": {"max_abs": vel_abs, "max_rel": vel_rel},
        "final_pressure": {"max_abs": pr_abs, "max_rel": pr_rel},
    }

    passed = (
        all(v["max_rel"] <= biofvm_tol for v in bio_metrics.values())
        and pos_abs <= mechanics_tol_um
        and vel_abs <= velocity_tol_um_per_min
        and pr_abs <= pressure_tol
    )

    report: dict[str, Any] = {
        "physicell_version": data["physicell_version"],
        "biofvm_version": data["biofvm_version"],
        "eps_dist": eps_dist,
        "biofvm_2d": bio_metrics,
        "mechanics_2d": mech_metrics,
        "tolerances": {
            "biofvm_rel": biofvm_tol,
            "mechanics_pos_um": mechanics_tol_um,
            "mechanics_vel_um_per_min": velocity_tol_um_per_min,
            "pressure_abs": pressure_tol,
        },
        "passed": passed,
    }
    if not passed:
        raise AssertionError(f"C++ PhysiCell parity failed tolerances: {json.dumps(report, indent=2)}")
    return report
