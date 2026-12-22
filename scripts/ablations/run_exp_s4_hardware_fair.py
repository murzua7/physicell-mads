"""Exp S4: Same-Server Hardware-Fair Benchmark (Compiled C++ PhysiCell OpenMP vs JAX CPU vs GPU).

Follows Table 4 of Multi-Agent Differentiable Simulators (arXiv:2612.22657) by running compiled
unmodified MathCancer/PhysiCell v1.14.2 OpenMP AND float64 JAX physicell-mads on the EXACT SAME
Xeon CPU cores (0 GPU) for an identical 14-day, 576-cell, 65x65 spheroid rollout, separating
differentiability + vectorization from GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from physicell_mads.spheroid_2d import (
    Spheroid2DConfig,
    default_spheroid_params,
    pack_unconstrained,
    simulate_spheroid_2d,
    unpack_unconstrained,
)

jax.config.update("jax_enable_x64", True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp S4: Same-server C++ OpenMP vs JAX CPU benchmark.")
    parser.add_argument("--cpp-bin", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cpp_json_path = args.out.parent / "cpp_spheroid_bench_raw.json"
    subprocess.run(
        [str(args.cpp_bin), "--threads", str(args.threads), "--out", str(cpp_json_path)],
        check=True,
    )
    cpp_raw = json.loads(cpp_json_path.read_text(encoding="utf-8"))

    cfg = Spheroid2DConfig()  # Exact 65x65, 576 cells, 112 macro steps x 20 bio x 8 mech
    th0 = pack_unconstrained(default_spheroid_params())
    eye5 = jnp.eye(5, dtype=jnp.float64)

    def loss_fn(th: jax.Array, *, use_remat: bool = False) -> jax.Array:
        _, ob = simulate_spheroid_2d(
            unpack_unconstrained(th), cfg, r_init_um=217.34, total_days=14.0, use_remat=use_remat
        )
        return jnp.mean((ob.r_area_um / 350.0) ** 2 + ob.phi**2 + ob.eta**2)

    fwd_jit = jax.jit(lambda th: loss_fn(th, use_remat=False))
    rev_jit = jax.jit(jax.value_and_grad(lambda th: loss_fn(th, use_remat=True)))
    jvp_jit = jax.jit(lambda th: jax.vmap(lambda e: jax.jvp(lambda t: loss_fn(t, use_remat=False), (th,), (e,)))(eye5))
    vmap6_fwd = jax.jit(jax.vmap(lambda th: loss_fn(th, use_remat=False)))
    th6 = jnp.tile(th0[None, :], (6, 1))

    # Compile & time JAX on the EXACT same CPU node (0 GPU)
    t_c0 = time.perf_counter()
    jax.block_until_ready(fwd_jit(th0))
    fwd_compile_s = time.perf_counter() - t_c0

    t_c1 = time.perf_counter()
    jax.block_until_ready(jvp_jit(th0))
    jvp_compile_s = time.perf_counter() - t_c1

    t_c2 = time.perf_counter()
    jax.block_until_ready(rev_jit(th0))
    rev_compile_s = time.perf_counter() - t_c2

    jax.block_until_ready(vmap6_fwd(th6))

    def _med(fn, arg, reps: int = 2) -> float:
        ts = []
        for _ in range(reps):
            s = time.perf_counter()
            out = fn(arg)
            jax.block_until_ready(out)
            ts.append(time.perf_counter() - s)
        return float(np.median(ts))

    jax_cpu_fwd_s = _med(fwd_jit, th0, reps=3)
    jax_cpu_jvp_s = _med(jvp_jit, th0, reps=2)
    jax_cpu_rev_s = _med(rev_jit, th0, reps=2)
    jax_cpu_6fwd_s = _med(vmap6_fwd, th6, reps=2)

    cpp_1t = float(cpp_raw["cpp_1thread_14d_fwd_s"])
    cpp_omp = float(cpp_raw["cpp_omp_14d_fwd_s"])
    # Central finite-difference 5D gradient in non-differentiable C++ costs 10 forward rollouts.
    cpp_omp_fd5_s = 10.0 * cpp_omp
    # Even if 6 C++ processes run 10 rollouts in parallel on 8 cores, best wall time is ceil(10/8)*cpp_1t = 2*cpp_1t
    cpp_mp_fd5_ideal_s = (10.0 / max(args.threads, 1)) * cpp_1t

    rep = {
        "experiment": "Exp S4: Same-Server Hardware-Fair Benchmark (C++ PhysiCell v1.14.2 OpenMP vs JAX CPU 0-GPU)",
        "locked_splits_opened": False,
        "host": platform.node(),
        "cpu_model": platform.processor() or os.uname().machine,
        "n_cpu_threads": args.threads,
        "jax_backend": jax.default_backend(),
        "workload": {
            "nx": 65,
            "ny": 65,
            "dx_um": 32.0,
            "n_cells": 576,
            "horizon_days": 14.0,
            "n_macro_steps": 112,
            "n_biofvm_substeps": 20,
            "n_mech_substeps": 8,
        },
        "cpp_physicell_v1_14_2_cpu": {
            **cpp_raw,
            "cpp_omp_central_fd_5d_grad_s": round(cpp_omp_fd5_s, 4),
            "cpp_embarrassingly_parallel_fd_5d_lower_bound_s": round(cpp_mp_fd5_ideal_s, 4),
        },
        "jax_physicell_mads_same_cpu_0gpu": {
            "fwd_compile_s": round(fwd_compile_s, 3),
            "jvp_compile_s": round(jvp_compile_s, 3),
            "rev_compile_s": round(rev_compile_s, 3),
            "fwd_14d_s": round(jax_cpu_fwd_s, 4),
            "vmap6_fwd_per_rollout_s": round(jax_cpu_6fwd_s / 6.0, 4),
            "jvp_5way_exact_grad_s": round(jax_cpu_jvp_s, 4),
            "rev_remat_exact_grad_s": round(jax_cpu_rev_s, 4),
        },
        "same_cpu_ratios": {
            "fwd_cpp_omp_over_jax_cpu": round(cpp_omp / max(jax_cpu_fwd_s, 1e-9), 3),
            "grad_cpp_omp_fd_over_jax_cpu_jvp": round(cpp_omp_fd5_s / max(jax_cpu_jvp_s, 1e-9), 3),
            "grad_cpp_omp_fd_over_jax_cpu_rev": round(cpp_omp_fd5_s / max(jax_cpu_rev_s, 1e-9), 3),
            "grad_cpp_mp_ideal_fd_over_jax_cpu_jvp": round(cpp_mp_fd5_ideal_s / max(jax_cpu_jvp_s, 1e-9), 3),
        },
    }
    args.out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(
        f"EXP_S4_OK cpp_1t={cpp_1t:.3f}s cpp_omp={cpp_omp:.3f}s "
        f"jax_cpu_fwd={jax_cpu_fwd_s:.3f}s jax_cpu_jvp={jax_cpu_jvp_s:.3f}s jax_cpu_rev={jax_cpu_rev_s:.3f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
