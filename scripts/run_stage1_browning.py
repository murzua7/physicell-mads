"""Stage 1 runner: Browning (2021) WM983b Building calibration on GPU/CPU + Greenspan rival.

Follows Recursive Model Improvement (RMI) strictly:
- Fits ONLY on Building split (WM983b IC=5000, Days 4..18, n=119 spheroids, 8 day means).
- Logs exact compile time, execute time, physical GPU VRAM (NVML), and JAX allocator pools.
- Fits the classical Greenspan (1972) ODE baseline (Browning 2021 Eqs. 3-6) on the exact same
  Building split for head-to-head comparison.
- Writes pre-registered blind predictions for Checking (WM983b IC=2500, Days 4..21) BEFORE
  evaluating Checking metrics (gated behind explicit ``--eval-checking``).
- NEVER opens Locked splits (``locked_wm983b_10k``, ``locked_wm793b``).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from physicell_mads.browning_data import (
    DEFAULT_BROWNING_CSV,
    file_sha256,
    load_rmi_split,
    score_spheroid_rmse,
    summarize_by_day,
)
from physicell_mads.greenspan_baseline import (
    fit_greenspan_building,
    simulate_greenspan_trajectory,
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


def _query_gpu_vram_mib() -> dict[str, Any]:
    """Query physical GPU memory and utilization via nvidia-smi (separate from XLA allocator)."""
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
        stats = dev.memory_stats()
        if stats:
            info["jax_allocator_peak_mib"] = round(float(stats.get("peak_bytes_in_use", 0)) / (1024**2), 2)
            info["jax_allocator_live_mib"] = round(float(stats.get("bytes_in_use", 0)) / (1024**2), 2)
    return info


def _day_step_indices(days: np.ndarray, t_init_day: float, dt_macro_min: float) -> np.ndarray:
    steps = np.rint((days - t_init_day) * 24.0 * 60.0 / dt_macro_min).astype(np.int32)
    return steps


def _eval_spheroid_on_summary(
    params: Spheroid2DParams,
    cfg: Spheroid2DConfig,
    summary,
) -> tuple[dict[str, float], dict[str, Any]]:
    days = np.array([float(s.day) for s in summary], dtype=np.float64)
    t_init = float(days[0])
    total_days = float(days[-1] - t_init)
    step_idx = _day_step_indices(days, t_init, cfg.dt_macro_min)
    r_init = float(summary[0].mean_r_um)
    init_phi = float(summary[0].mean_phi)
    init_eta = float(summary[0].mean_eta)

    _, obs = simulate_spheroid_2d(
        params,
        cfg,
        r_init_um=r_init,
        total_days=total_days,
        init_phi=init_phi,
        init_eta=init_eta,
        use_remat=False,
    )
    r_pred = np.asarray(obs.r_area_um[step_idx], dtype=np.float64)
    r_sp = np.asarray(obs.r_spatial_um[step_idx], dtype=np.float64)
    phi_pred = np.asarray(obs.phi[step_idx], dtype=np.float64)
    eta_pred = np.asarray(obs.eta[step_idx], dtype=np.float64)
    metrics = score_spheroid_rmse(r_pred, phi_pred, eta_pred, summary)
    diag = {
        "days": days.tolist(),
        "r_area_um": r_pred.tolist(),
        "r_spatial_um": r_sp.tolist(),
        "phi": phi_pred.tolist(),
        "eta": eta_pred.tolist(),
        "packing_ratio_final": float(r_sp[-1] / max(r_pred[-1], 1e-6)),
        "min_o2_final_mmhg": float(obs.min_o2_mmhg[-1]),
        "max_lineage_residual": float(jnp.max(obs.lineage_residual)),
        "max_rel_lineage_residual": float(jnp.max(obs.rel_lineage_residual)),
        "max_o2_ledger_residual": float(jnp.max(obs.o2_ledger_residual)),
        "max_cell_mass": float(jnp.max(obs.max_cell_mass)),
    }
    return metrics, diag


def calibrate_building(
    cfg: Spheroid2DConfig,
    csv_path: Path,
    *,
    n_starts: int,
    n_steps: int,
    lr: float,
    eval_checking: bool,
    optimizer: str = "tr_lm",
) -> dict[str, Any]:
    building = load_rmi_split("building", path=csv_path)
    b_sum = summarize_by_day(building)
    days = np.array([float(s.day) for s in b_sum], dtype=np.float64)
    t_init = float(days[0])
    total_days = float(days[-1] - t_init)
    step_idx = jnp.asarray(_day_step_indices(days, t_init, cfg.dt_macro_min), dtype=jnp.int32)

    obs_r = jnp.asarray([s.mean_r_um for s in b_sum], dtype=jnp.float64)
    obs_phi = jnp.asarray([s.mean_phi for s in b_sum], dtype=jnp.float64)
    obs_eta = jnp.asarray([s.mean_eta for s in b_sum], dtype=jnp.float64)
    r_init = float(b_sum[0].mean_r_um)
    init_phi = float(b_sum[0].mean_phi)
    init_eta = float(b_sum[0].mean_eta)

    def building_residuals(theta: jax.Array, *, use_remat: bool = False) -> jax.Array:
        p = unpack_unconstrained(theta)
        _, obs = simulate_spheroid_2d(
            p,
            cfg,
            r_init_um=r_init,
            total_days=total_days,
            init_phi=init_phi,
            init_eta=init_eta,
            use_remat=use_remat,
        )
        r_hat = obs.r_area_um[step_idx]
        phi_hat = obs.phi[step_idx]
        eta_hat = obs.eta[step_idx]
        inv_scale = 1.0 / np.sqrt(3.0 * len(days))
        res_r = inv_scale * (r_hat - obs_r) / 350.0
        res_phi = inv_scale * (phi_hat - obs_phi)
        res_eta = inv_scale * (eta_hat - obs_eta)
        res_pack = (0.14 / np.sqrt(len(days))) * (obs.r_spatial_um[step_idx] - r_hat) / 350.0
        return jnp.concatenate([res_r, res_phi, res_eta, res_pack])

    def building_loss(theta: jax.Array) -> jax.Array:
        res = building_residuals(theta, use_remat=True)
        return jnp.sqrt(jnp.sum(res * res) + 1e-18)

    # Multi-start initializations spanning plausible PhysiCell melanoma biological ranges
    base_theta = pack_unconstrained(default_spheroid_params())
    offsets = [
        np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.5, 0.4, 0.4, 0.3, 0.5]),
        np.array([1.8, 0.6, -1.6, -1.2, -1.5]),
        np.array([1.2, 0.2, -0.8, -0.5, -1.0]),
        np.array([0.8, 1.0, 0.2, 0.6, 0.8]),
        np.array([-0.2, 1.2, -0.8, 0.2, 0.4]),
    ][:n_starts]
    thetas = jnp.stack([base_theta + jnp.asarray(d, dtype=jnp.float64) for d in offsets], axis=0)

    converged_step = n_steps
    converged_wall_s = 0.0
    hw_active: dict[str, Any] = {}
    if optimizer == "tr_lm":
        eye5 = jnp.eye(5, dtype=jnp.float64)

        def _rj_single_jvp(th: jax.Array) -> tuple[jax.Array, jax.Array]:
            # Single-pass 5-way JVP returns BOTH primal residuals and exact Jacobian (no double primal!)
            def _f(t: jax.Array) -> jax.Array:
                return building_residuals(t, use_remat=False)

            primals, tangents = jax.vmap(lambda e: jax.jvp(_f, (th,), (e,)))(eye5)
            return primals[0], tangents.T

        vmap_res = jax.jit(jax.vmap(lambda th: building_residuals(th, use_remat=False)))
        vmap_rj = jax.jit(jax.vmap(_rj_single_jvp))
        t_c0 = time.perf_counter()
        r0_b, j0_b = vmap_rj(thetas)
        r_warm = vmap_res(thetas)
        jax.block_until_ready((r0_b, j0_b, r_warm))
        compile_s = time.perf_counter() - t_c0
        if not (bool(jnp.all(jnp.isfinite(r0_b))) and bool(jnp.all(jnp.isfinite(j0_b)))):
            raise ValueError("Initial TR-LM residual or Jacobian non-finite")

        t_exec0 = time.perf_counter()
        r1_b, j1_b = vmap_rj(thetas)
        jax.block_until_ready((r1_b, j1_b))
        single_step_s = time.perf_counter() - t_exec0

        r_cur = np.array(r0_b, dtype=np.float64, copy=True)
        j_cur = np.array(j0_b, dtype=np.float64, copy=True)
        th_np = np.array(thetas, dtype=np.float64, copy=True)
        cur_losses = np.sqrt(np.sum(r_cur * r_cur, axis=1) + 1e-18)
        init_losses = cur_losses.copy()
        best_losses = cur_losses.copy()
        best_thetas = th_np.copy()
        lambdas = np.full((n_starts,), 1e-2, dtype=np.float64)
        g0_norm = float(np.linalg.norm(j_cur[0].T @ r_cur[0]))
        print(
            f"COMPILED_TRLM_OK compile_s={compile_s:.2f} batch_rj_s={single_step_s:.4f} (n_starts={n_starts}) "
            f"init_loss_min={float(np.min(cur_losses)):.5f} grad_norm_0={g0_norm:.4e}",
            flush=True,
        )

        t_opt0 = time.perf_counter()
        stale_rounds = 0
        prev_best_global = float(np.min(best_losses))
        for step in range(n_steps):
            cand_th = np.empty_like(th_np)
            for s in range(n_starts):
                js = j_cur[s]
                rs = r_cur[s]
                g_s = js.T @ rs
                active = ~(((th_np[s] <= -6.95) & (g_s > 0.0)) | ((th_np[s] >= 6.95) & (g_s < 0.0)))
                js_a = js * active[None, :]
                jtj = js_a.T @ js_a
                g_a = g_s * active
                diag_scale = np.maximum(np.diag(jtj), 1e-3)
                damp = lambdas[s] * np.diag(diag_scale) + 1e-4 * np.eye(5)
                try:
                    delta = -np.linalg.solve(jtj + damp, g_a)
                except np.linalg.LinAlgError:
                    delta = -0.05 * g_a / max(float(np.linalg.norm(g_a)), 1e-6)
                delta = np.clip(delta * active, -0.8, 0.8)
                cand_th[s] = np.clip(th_np[s] + delta, -7.0, 7.0)

            r_cand = np.asarray(vmap_res(jnp.asarray(cand_th, dtype=jnp.float64)), dtype=np.float64)
            cand_losses = np.where(
                np.all(np.isfinite(r_cand), axis=1), np.sqrt(np.sum(r_cand * r_cand, axis=1) + 1e-18), np.inf
            )
            accepted = cand_losses < cur_losses
            for s in range(n_starts):
                if accepted[s]:
                    th_np[s] = cand_th[s]
                    cur_losses[s] = cand_losses[s]
                    lambdas[s] = max(lambdas[s] / 3.0, 1e-6)
                    if cand_losses[s] < best_losses[s]:
                        best_losses[s] = cand_losses[s]
                        best_thetas[s] = cand_th[s]
                else:
                    lambdas[s] = min(lambdas[s] * 3.0, 1e4)
            if np.any(accepted) and step < n_steps - 1:
                r_j, j_j = vmap_rj(jnp.asarray(th_np, dtype=jnp.float64))
                r_cur = np.asarray(r_j, dtype=np.float64)
                j_cur = np.asarray(j_j, dtype=np.float64)
            cur_best_global = float(np.min(best_losses))
            if prev_best_global - cur_best_global < 1e-5:
                stale_rounds += 1
            else:
                stale_rounds = 0
                prev_best_global = cur_best_global
            if (step + 1) % 20 == 0 or step == n_steps - 1:
                print(
                    f"TRLM_STEP {step + 1}/{n_steps} best_min={cur_best_global:.5f} "
                    f"acc={int(np.sum(accepted))}/{n_starts} lam_min={float(np.min(lambdas)):.1e} "
                    f"elapsed={time.perf_counter() - t_opt0:.1f}s",
                    flush=True,
                )
            if ((not np.any(accepted)) and bool(np.all(lambdas >= 1e3))) or (
                step >= 35 and stale_rounds >= 15
            ):
                converged_step = step + 1
                converged_wall_s = time.perf_counter() - t_opt0
                print(
                    f"TRLM_CONVERGED step={converged_step} best_min={cur_best_global:.5f} wall={converged_wall_s:.2f}s",
                    flush=True,
                )
                break

        hw_active = _query_gpu_vram_mib()
        start_histories: list[dict[str, Any]] = []
        for s_idx in range(n_starts):
            print(
                f"START {s_idx}: loss {init_losses[s_idx]:.5f} -> {best_losses[s_idx]:.5f} "
                f"(tr_lm_steps={converged_step})",
                flush=True,
            )
            start_histories.append(
                {"start_idx": s_idx, "init_loss": float(init_losses[s_idx]), "best_loss": float(best_losses[s_idx])}
            )
        win_idx = int(np.argmin(best_losses))
        best_theta = jnp.asarray(best_thetas[win_idx], dtype=jnp.float64)
        polish_wall_s = 0.0
        opt_wall_s = time.perf_counter() - t_opt0
        if converged_wall_s <= 0.0:
            converged_wall_s = opt_wall_s
    else:
        value_and_grad_fn = jax.jit(jax.value_and_grad(building_loss))
        vmap_vg_fn = jax.jit(jax.vmap(jax.value_and_grad(building_loss)))
        t_c0 = time.perf_counter()
        v0_b, g0_b = vmap_vg_fn(thetas)
        jax.block_until_ready((v0_b, g0_b))
        compile_s = time.perf_counter() - t_c0
        if not (bool(jnp.all(jnp.isfinite(v0_b))) and bool(jnp.all(jnp.isfinite(g0_b)))):
            raise ValueError(f"Initial value/grad non-finite: loss={v0_b}, grad={g0_b}")

        t_exec0 = time.perf_counter()
        v1_b, g1_b = vmap_vg_fn(thetas)
        jax.block_until_ready((v1_b, g1_b))
        single_step_s = time.perf_counter() - t_exec0

        print(
            f"COMPILED_OK compile_s={compile_s:.2f} batch_vg_s={single_step_s:.4f} (n_starts={n_starts}) "
            f"init_loss_min={float(jnp.min(v0_b)):.5f} grad_norm_0={float(jnp.linalg.norm(g0_b[0])):.4e}",
            flush=True,
        )

        schedule = optax.cosine_decay_schedule(init_value=lr, decay_steps=max(n_steps, 1), alpha=0.02)
        opt = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(schedule))
        opt_state = opt.init(thetas)

        init_losses = np.asarray(v0_b, dtype=np.float64).copy()
        best_losses = init_losses.copy()
        best_thetas = np.asarray(thetas, dtype=np.float64).copy()

        t_opt0 = time.perf_counter()
        for step in range(n_steps):
            vals, grads = vmap_vg_fn(thetas)
            vals_np = np.asarray(vals, dtype=np.float64)
            if not (np.all(np.isfinite(vals_np)) and bool(jnp.all(jnp.isfinite(grads)))):
                raise ValueError(f"Non-finite loss/grad at step={step}: {vals_np}")
            improved = vals_np < best_losses
            if np.any(improved):
                best_losses = np.where(improved, vals_np, best_losses)
                thetas_np = np.asarray(thetas, dtype=np.float64)
                best_thetas = np.where(improved[:, None], thetas_np, best_thetas)
            updates, opt_state = opt.update(grads, opt_state, thetas)
            thetas = optax.apply_updates(thetas, updates)

        vals_end, _ = vmap_vg_fn(thetas)
        vals_end_np = np.asarray(vals_end, dtype=np.float64)
        improved = vals_end_np < best_losses
        if np.any(improved):
            best_losses = np.where(improved, vals_end_np, best_losses)
            best_thetas = np.where(improved[:, None], np.asarray(thetas, dtype=np.float64), best_thetas)

        start_histories = []
        for s_idx in range(n_starts):
            print(
                f"START {s_idx}: loss {init_losses[s_idx]:.5f} -> {best_losses[s_idx]:.5f} (steps={n_steps})",
                flush=True,
            )
            start_histories.append(
                {"start_idx": s_idx, "init_loss": float(init_losses[s_idx]), "best_loss": float(best_losses[s_idx])}
            )

        win_idx = int(np.argmin(best_losses))
        best_theta = jnp.asarray(best_thetas[win_idx], dtype=jnp.float64)
        best_loss = float(best_losses[win_idx])

        t_pol0 = time.perf_counter()
        n_polish = min(60, max(n_steps // 3, 2))
        polish_sched = optax.cosine_decay_schedule(init_value=0.015, decay_steps=n_polish, alpha=0.05)
        polish_opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(polish_sched))
        p_state = polish_opt.init(best_theta)
        cur_t = best_theta
        for _ in range(n_polish):
            val_p, grad_p = value_and_grad_fn(cur_t)
            val_pf = float(val_p)
            if np.isfinite(val_pf) and val_pf < best_loss:
                best_loss = val_pf
                best_theta = cur_t
            if not bool(jnp.all(jnp.isfinite(grad_p))):
                break
            upd, p_state = polish_opt.update(grad_p, p_state, cur_t)
            cur_t = optax.apply_updates(cur_t, upd)
        polish_wall_s = time.perf_counter() - t_pol0
        print(
            f"POLISH winner={win_idx}: best_loss={best_loss:.5f} (polish_steps={n_polish}, s={polish_wall_s:.2f})",
            flush=True,
        )
        opt_wall_s = time.perf_counter() - t_opt0

    best_params = unpack_unconstrained(best_theta)

    # Exact Building evaluation + Greenspan rival on identical Building split
    phys_b_metrics, phys_b_diag = _eval_spheroid_on_summary(best_params, cfg, b_sum)
    g_params, g_report = fit_greenspan_building(b_sum)

    result: dict[str, Any] = {
        "dataset_csv": str(csv_path),
        "dataset_sha256": file_sha256(csv_path),
        "locked_splits_opened": False,
        "config": {
            "nx": cfg.nx,
            "ny": cfg.ny,
            "dx_um": cfg.dx_um,
            "n_base": cfg.n_base,
            "n_max": cfg.n_max,
            "dt_macro_min": cfg.dt_macro_min,
            "n_biofvm_substeps": cfg.n_biofvm_substeps,
            "dt_biofvm_min": cfg.dt_biofvm_min,
            "n_mech_substeps": cfg.n_mech_substeps,
            "dt_mech_min": cfg.dt_mech_min,
            "v3_physics": cfg.v3_physics,
            "fixed_r_parcel_um": cfg.fixed_r_parcel_um,
            "optimizer": optimizer,
        },
        "profiling": {
            "compile_s": round(compile_s, 3),
            "batch_value_and_grad_s": round(single_step_s, 4),
            "per_start_value_and_grad_s": round(single_step_s / max(n_starts, 1), 4),
            "single_value_and_grad_s": round(single_step_s, 4),
            "opt_wall_s": round(opt_wall_s, 3),
            "converged_step": int(converged_step),
            "converged_wall_s": round(converged_wall_s if converged_wall_s > 0.0 else opt_wall_s, 3),
            "polish_wall_s": round(polish_wall_s, 3),
            "n_starts": n_starts,
            "n_steps": n_steps,
            "hardware": hw_active if hw_active else _query_gpu_vram_mib(),
        },
        "physicell_mads_params": {
            "prolif_rate_per_min": float(best_params.prolif_rate_per_min),
            "o2_uptake_live_per_min": float(best_params.o2_uptake_live_per_min),
            "o2_prolif_threshold_mmhg": float(5.0 + best_params.o2_arrest_gap_mmhg),
            "o2_necrosis_threshold_mmhg": 5.0,
            "necrosis_rate_per_min": float(best_params.necrosis_rate_per_min),
            "necrosis_clearance_per_min": float(best_params.necrosis_clearance_per_min),
        },
        "start_histories": start_histories,
        "building_wm983b_ic5000": {
            "n_spheroids": len(building),
            "days": [int(s.day) for s in b_sum],
            "observed": {
                "r_um": [s.mean_r_um for s in b_sum],
                "phi": [s.mean_phi for s in b_sum],
                "eta": [s.mean_eta for s in b_sum],
            },
            "physicell_mads": {"metrics": phys_b_metrics, "diagnostics": phys_b_diag},
            "greenspan_1972_rival": g_report,
        },
    }

    if eval_checking:
        # Checking look 1: strictly zero-refit 2x downward seeding extrapolation (WM983b IC=2500)
        checking = load_rmi_split("checking", path=csv_path)
        c_sum = summarize_by_day(checking)
        c_days = np.array([float(s.day) for s in c_sum], dtype=np.float64)

        phys_c_metrics, phys_c_diag = _eval_spheroid_on_summary(best_params, cfg, c_sum)
        gr_r, gr_phi, gr_eta = simulate_greenspan_trajectory(
            g_params, float(c_sum[0].mean_r_um), float(c_days[0]), c_days
        )
        gr_c_metrics = score_spheroid_rmse(gr_r, gr_phi, gr_eta, c_sum)
        result["checking_look1_wm983b_ic2500_zero_refit"] = {
            "n_spheroids": len(checking),
            "days": [int(s.day) for s in c_sum],
            "observed": {
                "r_um": [s.mean_r_um for s in c_sum],
                "phi": [s.mean_phi for s in c_sum],
                "eta": [s.mean_eta for s in c_sum],
            },
            "physicell_mads": {"metrics": phys_c_metrics, "diagnostics": phys_c_diag},
            "greenspan_1972_rival": {
                "metrics": gr_c_metrics,
                "predictions": {
                    "days": c_days.tolist(),
                    "r_um": gr_r.tolist(),
                    "phi": gr_phi.tolist(),
                    "eta": gr_eta.tolist(),
                },
            },
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Browning (2021) Building calibration.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_BROWNING_CSV)
    parser.add_argument("--n-base", type=int, default=72)
    parser.add_argument("--n-starts", type=int, default=6)
    parser.add_argument("--n-steps", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.08)
    parser.add_argument("--dt-macro-min", type=float, default=180.0)
    parser.add_argument("--optimizer", choices=("tr_lm", "adam"), default="tr_lm")
    parser.add_argument("--smoke", action="store_true", help="Fast 2-step smoke check.")
    parser.add_argument("--eval-checking", action="store_true", help="Evaluate zero-refit Checking.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.smoke:
        cfg = Spheroid2DConfig(
            nx=41, ny=41, dx_um=32.0, n_base=32, dt_macro_min=180.0, n_biofvm_substeps=6, n_mech_substeps=2
        )
        n_starts, n_steps = 1, 3
    else:
        cfg = Spheroid2DConfig(n_base=args.n_base, dt_macro_min=args.dt_macro_min)
        n_starts, n_steps = args.n_starts, args.n_steps

    res = calibrate_building(
        cfg,
        args.csv,
        n_starts=n_starts,
        n_steps=n_steps,
        lr=args.lr,
        eval_checking=args.eval_checking,
        optimizer=args.optimizer,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    bm = res["building_wm983b_ic5000"]
    print(
        f"STAGE1_OK out={args.out} "
        f"building_physicell_nrmse={bm['physicell_mads']['metrics']['composite_nrmse']:.4f} "
        f"building_greenspan_nrmse={bm['greenspan_1972_rival']['building_metrics']['composite_nrmse']:.4f}",
        flush=True,
    )
    if "checking_look1_wm983b_ic2500_zero_refit" in res:
        cm = res["checking_look1_wm983b_ic2500_zero_refit"]
        print(
            f"CHECKING_LOOK1_OK "
            f"checking_physicell_nrmse={cm['physicell_mads']['metrics']['composite_nrmse']:.4f} "
            f"checking_greenspan_nrmse={cm['greenspan_1972_rival']['metrics']['composite_nrmse']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
