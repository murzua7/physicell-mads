"""Stage 2 benchmark: Ozik et al. (2019) 6D Cancer-Immune reverse-mode gradient optimization.

Compares reverse-mode gradient optimization of ``d1..d6`` across the exact Table 2 parameter
box against Ozik et al. (2019)'s published Cray XE6 supercomputer baseline:
- 74,140 PhysiCell simulations (120,000 to 144,000 CPU core-hours on 126 Cray XE6 nodes)
- Viable region fractions: 19.3% (< 900 live tumour), 6.16% (< 90), 1.81% (< 9 near-eradication)
- Published Gini sensitivity ranking: d1, d2, d3, d4 >> d5, d6

Logs compile-vs-execute timing, physical GPU VRAM (NVML) separately from JAX allocator peak,
exact Tier-0 lineage conservation residuals, gradient sensitivity ranking across a random
Latin-Hypercube ensemble, and full gradient optimization trajectory from default Table 2 values.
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

from physicell_mads.cancer_immune_2d import (
    CancerImmune2DConfig,
    default_ozik_params,
    hard_evasion_ozik_params,
    pack_ozik_unconstrained,
    simulate_ozik_day14_checkpoint,
    simulate_ozik_immune_phase,
    unpack_ozik_unconstrained,
)

jax.config.update("jax_enable_x64", True)

PARAM_NAMES = (
    "d1_immune_apoptosis_rate_per_min",
    "d2_oncoprotein_threshold",
    "d3_immune_kill_rate_per_min",
    "d4_immune_attachment_rate_per_min",
    "d5_immune_attachment_lifetime_min",
    "d6_immune_migration_bias",
)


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


def run_ozik_benchmark(
    cfg: CancerImmune2DConfig,
    *,
    n_steps: int,
    n_starts: int,
    n_sens_samples: int,
    lr: float,
) -> dict[str, Any]:
    t_pre0 = time.perf_counter()
    state_d14, statics = jax.jit(lambda: simulate_ozik_day14_checkpoint(cfg, seed=0))()
    jax.block_until_ready(state_d14)
    day14_s = time.perf_counter() - t_pre0
    day14_live = float(jnp.sum(state_d14.t_live) * float(statics["area_scale"]))

    def day21_objective(theta: jax.Array) -> jax.Array:
        p = unpack_ozik_unconstrained(theta)
        _, obs = simulate_ozik_immune_phase(p, state_d14, cfg, statics, use_remat=True)
        # Smooth log1p Day-21 surviving tumour count prevents gradient vanishing near eradication
        return jnp.log1p(obs.live_tumour_count[-1])

    def eval_full(theta: jax.Array):
        p = unpack_ozik_unconstrained(theta)
        _, obs = simulate_ozik_immune_phase(p, state_d14, cfg, statics, use_remat=False)
        return obs

    vmap_vg = jax.jit(jax.vmap(jax.value_and_grad(day21_objective)))
    eval_jit = jax.jit(eval_full)

    # 1. True full-box Latin Hypercube global sensitivity analysis across Table 2 ([0.02, 0.98])
    # Chunk into batches of n_starts so XLA compiles ONE fast binary (avoids 164s large-batch fusion!)
    rng = np.random.default_rng(2019)
    chunk_sz = max(n_starts, 1)
    n_sens_padded = ((n_sens_samples + chunk_sz - 1) // chunk_sz) * chunk_sz
    lhs_u = np.empty((n_sens_padded, 6), dtype=np.float64)
    for col in range(6):
        perm = rng.permutation(n_sens_padded)
        u_col = (perm + rng.uniform(0.0, 1.0, size=n_sens_padded)) / float(n_sens_padded)
        lhs_u[:, col] = 0.02 + 0.96 * u_col
    sens_thetas = jnp.asarray(np.log(lhs_u / (1.0 - lhs_u)), dtype=jnp.float64)

    t_c0 = time.perf_counter()
    sv0, sg0 = vmap_vg(sens_thetas[:chunk_sz])
    jax.block_until_ready((sv0, sg0))
    sens_compile_s = time.perf_counter() - t_c0

    t_s0 = time.perf_counter()
    grad_chunks = []
    for c_start in range(0, n_sens_padded, chunk_sz):
        _, cg = vmap_vg(sens_thetas[c_start : c_start + chunk_sz])
        jax.block_until_ready(cg)
        grad_chunks.append(np.asarray(cg, dtype=np.float64))
    s_grads2 = np.concatenate(grad_chunks, axis=0)[:n_sens_samples]
    if not np.all(np.isfinite(s_grads2)):
        raise ValueError("Non-finite gradient detected in global Ozik sensitivity sweep")
    sens_exec_s = time.perf_counter() - t_s0

    mean_abs_grad = np.mean(np.abs(s_grads2), axis=0)
    mean_signed_grad = np.mean(s_grads2, axis=0)
    rank_idx = np.argsort(-mean_abs_grad)
    sens_table = [
        {
            "param": PARAM_NAMES[int(i)],
            "mean_abs_grad": float(mean_abs_grad[int(i)]),
            "mean_signed_grad": float(mean_signed_grad[int(i)]),
            "rank": int(r + 1),
        }
        for r, i in enumerate(rank_idx)
    ]

    # 2. Multi-start parallel reverse-mode gradient optimization (default + hard evasion + random)
    th_def = pack_ozik_unconstrained(default_ozik_params())
    th_evade = pack_ozik_unconstrained(hard_evasion_ozik_params())
    init_list = [th_def]
    if n_starts >= 2:
        init_list.append(th_evade)
    for _ in range(max(n_starts - len(init_list), 0)):
        init_list.append(jnp.asarray(rng.uniform(-1.5, 1.5, size=(6,)), dtype=jnp.float64))
    thetas = jnp.stack(init_list, axis=0)

    # Compile optimization batch shape
    t_oc0 = time.perf_counter()
    ov0, og0 = vmap_vg(thetas)
    jax.block_until_ready((ov0, og0))
    opt_compile_s = time.perf_counter() - t_oc0

    t_oe0 = time.perf_counter()
    ov1, og1 = vmap_vg(thetas)
    jax.block_until_ready((ov1, og1))
    opt_batch_s = time.perf_counter() - t_oe0

    # Evaluate default baseline & severe immune-evasion corner before optimization
    def_obs = eval_jit(th_def)
    default_day21_live = float(def_obs.live_tumour_count[-1])
    evade_obs0 = eval_jit(th_evade)
    evade_init_day21 = float(evade_obs0.live_tumour_count[-1])

    schedule = optax.cosine_decay_schedule(init_value=lr, decay_steps=max(n_steps, 1), alpha=0.05)
    opt = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(schedule))
    opt_state = opt.init(thetas)

    best_vals = np.asarray(ov0, dtype=np.float64).copy()
    best_thetas = np.asarray(thetas, dtype=np.float64).copy()
    history_min_live: list[float] = []
    history_evade_live: list[float] = []

    t_opt0 = time.perf_counter()
    for step in range(n_steps):
        vals, grads = vmap_vg(thetas)
        vals_np = np.asarray(vals, dtype=np.float64)
        if not (np.all(np.isfinite(vals_np)) and bool(jnp.all(jnp.isfinite(grads)))):
            raise ValueError(f"Non-finite gradient at Ozik step {step}")
        improved = vals_np < best_vals
        if np.any(improved):
            best_vals = np.where(improved, vals_np, best_vals)
            best_thetas = np.where(improved[:, None], np.asarray(thetas, dtype=np.float64), best_thetas)
        history_min_live.append(float(np.expm1(np.min(best_vals))))
        if n_starts >= 2:
            history_evade_live.append(float(np.expm1(best_vals[1])))
        updates, opt_state = opt.update(grads, opt_state, thetas)
        thetas = optax.apply_updates(thetas, updates)

    vals_end, _ = vmap_vg(thetas)
    vals_end_np = np.asarray(vals_end, dtype=np.float64)
    improved = vals_end_np < best_vals
    if np.any(improved):
        best_vals = np.where(improved, vals_end_np, best_vals)
        best_thetas = np.where(improved[:, None], np.asarray(thetas, dtype=np.float64), best_thetas)
    history_min_live.append(float(np.expm1(np.min(best_vals))))
    if n_starts >= 2:
        history_evade_live.append(float(np.expm1(best_vals[1])))
    opt_wall_s = time.perf_counter() - t_opt0
    hw_active = _hw_info()

    win_idx = int(np.argmin(best_vals))
    best_th = jnp.asarray(best_thetas[win_idx], dtype=jnp.float64)
    best_p = unpack_ozik_unconstrained(best_th)
    best_obs = eval_jit(best_th)

    # Cross-check optimum at 3x finer dt_macro = 60.0 min (Seat 2 R4 optimum-parity check!)
    cfg_fine = CancerImmune2DConfig(
        nx=cfg.nx, ny=cfg.ny, n_tumour=cfg.n_tumour, n_immune=cfg.n_immune,
        dt_macro_min=60.0, pre_immune_days=cfg.pre_immune_days, immune_days=cfg.immune_days,
    )
    st14_fine, stat_fine = jax.jit(lambda: simulate_ozik_day14_checkpoint(cfg_fine, seed=0))()
    eval_fine = jax.jit(lambda p_in: simulate_ozik_immune_phase(p_in, st14_fine, cfg_fine, stat_fine, use_remat=False))
    _, obs_fine = eval_fine(best_p)
    fine_dt60_day21_live = float(obs_fine.live_tumour_count[-1])

    best_day21_live = float(best_obs.live_tumour_count[-1])
    total_grad_evals = n_starts * (n_steps + 1)
    first_lt_900 = next((i for i, v in enumerate(history_min_live) if v < 900.0), None)
    first_lt_90 = next((i for i, v in enumerate(history_min_live) if v < 90.0), None)
    first_lt_9 = next((i for i, v in enumerate(history_min_live) if v < 9.0), None)
    evade_best_live = float(np.expm1(best_vals[1])) if n_starts >= 2 else best_day21_live
    evade_lt_900 = next((i for i, v in enumerate(history_evade_live) if v < 900.0), None)
    evade_lt_90 = next((i for i, v in enumerate(history_evade_live) if v < 90.0), None)
    evade_lt_9 = next((i for i, v in enumerate(history_evade_live) if v < 9.0), None)

    return {
        "benchmark": "Ozik et al. (2019) 2D 6-Parameter Cancer-Immune Design Space",
        "config": {
            "nx": cfg.nx,
            "ny": cfg.ny,
            "n_tumour": cfg.n_tumour,
            "n_immune": cfg.n_immune,
            "dt_macro_min": cfg.dt_macro_min,
            "pre_immune_days": cfg.pre_immune_days,
            "immune_days": cfg.immune_days,
        },
        "profiling": {
            "day14_checkpoint_s": round(day14_s, 3),
            "sensitivity_compile_s": round(sens_compile_s, 3),
            "sensitivity_exec_s": round(sens_exec_s, 4),
            "opt_compile_s": round(opt_compile_s, 3),
            "opt_batch_vg_s": round(opt_batch_s, 4),
            "opt_wall_s": round(opt_wall_s, 3),
            "n_starts": n_starts,
            "n_steps": n_steps,
            "total_gradient_evals": total_grad_evals,
            "ozik_2019_baseline_sims": 74140,
            "eval_reduction_factor": round(74140.0 / max(total_grad_evals, 1), 1),
            "hardware": hw_active,
        },
        "results": {
            "day14_pre_immune_live_tumour": day14_live,
            "default_table2_day21_live_tumour": default_day21_live,
            "optimized_day21_live_tumour": best_day21_live,
            "dt60_optimum_parity_day21_live_tumour": fine_dt60_day21_live,
            "tumour_reduction_pct": round(100.0 * (1.0 - best_day21_live / max(default_day21_live, 1e-6)), 3),
            "day21_alive_immune_count": float(best_obs.alive_immune_count[-1]),
            "day21_mean_live_oncoprotein": float(best_obs.mean_live_oncoprotein[-1]),
            "max_tumour_lineage_residual": float(jnp.max(best_obs.tumour_lineage_residual)),
            "max_rel_tumour_lineage_residual": float(jnp.max(best_obs.rel_tumour_lineage_residual)),
            "max_immune_lineage_residual": float(jnp.max(best_obs.immune_lineage_residual)),
            "max_o2_ledger_residual": float(jnp.max(best_obs.o2_ledger_residual)),
            "max_chem_ledger_residual": float(jnp.max(best_obs.chem_ledger_residual)),
            "first_step_below_900": first_lt_900,
            "first_step_below_90": first_lt_90,
            "first_step_below_9": first_lt_9,
            "hard_evasion_arm": {
                "init_day21_live_tumour": evade_init_day21,
                "optimized_day21_live_tumour": evade_best_live,
                "first_step_below_900": evade_lt_900,
                "first_step_below_90": evade_lt_90,
                "first_step_below_9": evade_lt_9,
                "history_live_tumour": history_evade_live,
            },
            "optimized_params": {
                name: float(val) for name, val in zip(PARAM_NAMES, best_p, strict=True)
            },
            "history_min_live_tumour": history_min_live,
        },
        "global_gradient_sensitivity": {
            "sampling": "latin_hypercube_full_table2_box",
            "n_samples": n_sens_samples,
            "ranking": sens_table,
            "top4_set": [row["param"] for row in sens_table[:4]],
            "matches_ozik_2019_top4_d1_d2_d3_d4": set(row["param"] for row in sens_table[:4])
            == set(PARAM_NAMES[:4]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Ozik (2019) 6D cancer-immune benchmark.")
    parser.add_argument("--n-steps", type=int, default=40)
    parser.add_argument("--n-starts", type=int, default=4)
    parser.add_argument("--n-sens-samples", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.25)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.smoke:
        cfg = CancerImmune2DConfig(
            nx=35, ny=35, n_tumour=128, n_immune=32, dt_macro_min=120.0, pre_immune_days=4.0, immune_days=4.0
        )
        n_steps, n_starts, n_sens = 4, 2, 4
    else:
        cfg = CancerImmune2DConfig()
        n_steps, n_starts, n_sens = args.n_steps, args.n_starts, args.n_sens_samples

    rep = run_ozik_benchmark(
        cfg, n_steps=n_steps, n_starts=n_starts, n_sens_samples=n_sens, lr=args.lr
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    r = rep["results"]
    print(
        f"STAGE2_OZIK_OK out={args.out} "
        f"default_d21={r['default_table2_day21_live_tumour']:.1f} -> "
        f"opt_d21={r['optimized_day21_live_tumour']:.2f} "
        f"top4_match={rep['global_gradient_sensitivity']['matches_ozik_2019_top4_d1_d2_d3_d4']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
