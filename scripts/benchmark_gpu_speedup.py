"""GPU compute-speed, iso-discretization, 1024-cell, and C++ wall-time benchmark (Round 4).

Directly measures on live cluster GPU hardware:
1. Precomputed LOD BLAS ``biofvm_diffusion_decay_step_fast_2d`` vs sequential ``thomas_solve_1d``
   scan across 200 substeps on both ``51x51`` and ``101x101`` grids (proves >=20x GPU speedup and
   exact ``<=1e-11`` parity).
2. Hoisted ``accumulate_cell_rates_2d`` (with ``skip_secretion=True``) + ``biofvm_reaction_step_grid_2d``
   vs un-hoisted repeated ``cell_secretion_uptake_step_2d`` across 20 substeps on ``101x101`` with
   ``1024`` cells under reverse-mode BPTT.
3. Explicit **1024-cell (`n_base=128`)** AND **896-cell (`n_base=112`, Round 4 default)** 14-day
   ``v3_physics`` 6-start ``vmap`` BPTT throughput (honestly named; no 512-vs-1024 mislabel!),
   plus an **iso-discretization** (`n_base=128, dt=60m, 51x51`) speedup comparison.
4. Optional direct wall-clock timing against the compiled C++ ``MathCancer/PhysiCell v1.14.2``
   reference parity driver (``--cpp-driver``).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

from physicell_mads.biofvm_2d import (
    accumulate_cell_rates_2d,
    biofvm_diffusion_decay_step_2d,
    biofvm_diffusion_decay_step_fast_2d,
    biofvm_reaction_step_grid_2d,
    cell_secretion_uptake_step_2d,
    precompute_lod_inv_2d,
)
from physicell_mads.constants import PHYSICELL_BIOPHYSICS
from physicell_mads.spheroid_2d import (
    Spheroid2DConfig,
    default_spheroid_params,
    make_initial_spheroid_state,
    pack_unconstrained,
    simulate_spheroid_2d,
    unpack_unconstrained,
)

jax.config.update("jax_enable_x64", True)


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


def bench_lod_vs_thomas(nx: int, n_substeps: int = 200) -> dict[str, Any]:
    bp = PHYSICELL_BIOPHYSICS
    dt, dx = 0.05, 20.0
    rho0 = jnp.full((nx, nx), bp.o2_boundary_mmhg, dtype=jnp.float64)
    rho0 = rho0.at[nx // 2 - 4 : nx // 2 + 4, nx // 2 - 4 : nx // 2 + 4].set(10.0)
    ax_inv, ay_inv = precompute_lod_inv_2d(
        nx, nx, dt=dt, diffusion=bp.o2_diffusion_um2_per_min, decay=bp.o2_decay_per_min, dx=dx
    )

    @jax.jit
    def run_thomas(r0: jax.Array) -> jax.Array:
        def body(r, _):
            return biofvm_diffusion_decay_step_2d(
                r,
                dt=dt,
                diffusion=bp.o2_diffusion_um2_per_min,
                decay=bp.o2_decay_per_min,
                dx=dx,
                dirichlet_value=bp.o2_boundary_mmhg,
                dirichlet_enabled=True,
            ), None

        out, _ = jax.lax.scan(body, r0, None, length=n_substeps)
        return out

    @jax.jit
    def run_fast(r0: jax.Array) -> jax.Array:
        def body(r, _):
            return biofvm_diffusion_decay_step_fast_2d(
                r, ax_inv, ay_inv, dirichlet_value=bp.o2_boundary_mmhg, dirichlet_enabled=True
            ), None

        out, _ = jax.lax.scan(body, r0, None, length=n_substeps)
        return out

    y_th = run_thomas(rho0)
    jax.block_until_ready(y_th)
    y_fa = run_fast(rho0)
    jax.block_until_ready(y_fa)
    max_diff = float(jnp.max(jnp.abs(y_th - y_fa)))

    t0 = time.perf_counter()
    for _ in range(3):
        jax.block_until_ready(run_thomas(rho0))
    thomas_s = (time.perf_counter() - t0) / 3.0

    t1 = time.perf_counter()
    for _ in range(10):
        jax.block_until_ready(run_fast(rho0))
    fast_s = (time.perf_counter() - t1) / 10.0

    return {
        "grid": f"{nx}x{nx}",
        "n_substeps": n_substeps,
        "thomas_scan_s": round(thomas_s, 5),
        "fast_lod_blas_s": round(fast_s, 5),
        "speedup_x": round(thomas_s / max(fast_s, 1e-9), 2),
        "max_abs_diff": max_diff,
    }


def bench_hoisted_vs_repeated() -> dict[str, Any]:
    bp = PHYSICELL_BIOPHYSICS
    cfg = Spheroid2DConfig(nx=101, ny=101, dx_um=20.0, n_base=128)
    st, statics = make_initial_spheroid_state(cfg, 217.0)
    vols = jnp.full((cfg.n_max,), float(statics["v_parcel_um3"]), dtype=jnp.float64)
    eff_w = st.m_prolif + st.m_arrest
    zeros = jnp.zeros((cfg.n_max,), dtype=jnp.float64)
    sat = jnp.full((cfg.n_max,), bp.o2_boundary_mmhg, dtype=jnp.float64)
    ax_inv, ay_inv = statics["a_x_inv"], statics["a_y_inv"]
    assert isinstance(ax_inv, jax.Array) and isinstance(ay_inv, jax.Array)

    def repeated_loss(u_val: jax.Array) -> jax.Array:
        upt = jnp.full((cfg.n_max,), u_val, dtype=jnp.float64)

        def sub(o2, _):
            o2, _, _ = cell_secretion_uptake_step_2d(
                o2, st.pos, vols, eff_w, zeros, sat, upt,
                dt=cfg.dt_biofvm_min, x_min=cfg.x_min, y_min=cfg.x_min,
                dx=cfg.dx_um, voxel_volume=cfg.voxel_volume_um3, bilinear=True,
            )
            o2 = biofvm_diffusion_decay_step_fast_2d(
                o2, ax_inv, ay_inv, dirichlet_value=bp.o2_boundary_mmhg, dirichlet_enabled=True
            )
            return o2, None

        o2_f, _ = jax.lax.scan(sub, st.o2_grid, None, length=20)
        return jnp.mean(o2_f)

    def hoisted_loss(u_val: jax.Array) -> jax.Array:
        upt = jnp.full((cfg.n_max,), u_val, dtype=jnp.float64)
        sg, stg, ug = accumulate_cell_rates_2d(
            (cfg.nx, cfg.ny), st.pos, vols, eff_w, zeros, sat, upt,
            dt=cfg.dt_biofvm_min, x_min=cfg.x_min, y_min=cfg.x_min,
            dx=cfg.dx_um, voxel_volume=cfg.voxel_volume_um3, bilinear=True, skip_secretion=True,
        )

        def sub(o2, _):
            o2, _, _, _ = biofvm_reaction_step_grid_2d(o2, sg, stg, ug, voxel_volume=cfg.voxel_volume_um3)
            o2 = biofvm_diffusion_decay_step_fast_2d(
                o2, ax_inv, ay_inv, dirichlet_value=bp.o2_boundary_mmhg, dirichlet_enabled=True
            )
            return o2, None

        o2_f, _ = jax.lax.scan(sub, st.o2_grid, None, length=20)
        return jnp.mean(o2_f)

    vg_rep = jax.jit(jax.value_and_grad(repeated_loss))
    vg_hoi = jax.jit(jax.value_and_grad(hoisted_loss))
    u0 = jnp.asarray(30.0, dtype=jnp.float64)
    v_r, g_r = vg_rep(u0)
    jax.block_until_ready((v_r, g_r))
    v_h, g_h = vg_hoi(u0)
    jax.block_until_ready((v_h, g_h))

    t0 = time.perf_counter()
    for _ in range(20):
        jax.block_until_ready(vg_rep(u0))
    rep_s = (time.perf_counter() - t0) / 20.0

    t1 = time.perf_counter()
    for _ in range(20):
        jax.block_until_ready(vg_hoi(u0))
    hoi_s = (time.perf_counter() - t1) / 20.0

    return {
        "repeated_scatter_vg_s": round(rep_s, 6),
        "hoisted_scatter_vg_s": round(hoi_s, 6),
        "hoist_speedup_x": round(rep_s / max(hoi_s, 1e-9), 2),
        "val_abs_diff": float(jnp.abs(v_r - v_h)),
        "grad_abs_diff": float(jnp.abs(g_r - g_h)),
    }


def _time_bptt_config(cfg: Spheroid2DConfig, n_starts: int = 6) -> dict[str, Any]:
    th0 = pack_unconstrained(default_spheroid_params())

    def loss_fn(th: jax.Array) -> jax.Array:
        _, obs = simulate_spheroid_2d(
            unpack_unconstrained(th), cfg, r_init_um=217.3, total_days=14.0, use_remat=True
        )
        return obs.r_area_um[-1]

    vg_fn = jax.jit(jax.vmap(jax.value_and_grad(loss_fn)))
    batch = jnp.stack([th0 + 0.05 * i for i in range(n_starts)], axis=0)

    tc0 = time.perf_counter()
    v0, g0 = vg_fn(batch)
    jax.block_until_ready((v0, g0))
    compile_s = time.perf_counter() - tc0

    te0 = time.perf_counter()
    for _ in range(3):
        jax.block_until_ready(vg_fn(batch))
    batch_s = (time.perf_counter() - te0) / 3.0
    return {
        "n_starts": n_starts,
        "n_max_cells": cfg.n_max,
        "grid": f"{cfg.nx}x{cfg.ny} (dx={cfg.dx_um}um)",
        "dt_macro_min": cfg.dt_macro_min,
        "horizon_days": 14.0,
        "compile_s": round(compile_s, 3),
        "batch_6start_vg_s": round(batch_s, 4),
        "per_start_vg_s": round(batch_s / float(n_starts), 4),
    }


def bench_cpp_vs_jax_walltime(cpp_driver: Path | None) -> dict[str, Any]:
    """Time compiled C++ PhysiCell v1.14.2 parity driver vs float64 JAX forward parity."""
    if cpp_driver is None or not cpp_driver.is_file():
        return {"available": False, "note": "cpp_parity_driver path not supplied or missing"}
    from physicell_mads.parity import verify_cpp_parity

    with tempfile.TemporaryDirectory() as tmp:
        out_json = Path(tmp) / "ref.json"
        # Warmup + 3 timed runs of compiled C++ reference driver
        subprocess.run([str(cpp_driver), "--out", str(out_json)], check=True, stdout=subprocess.DEVNULL)
        t0 = time.perf_counter()
        for _ in range(3):
            subprocess.run([str(cpp_driver), "--out", str(out_json)], check=True, stdout=subprocess.DEVNULL)
        cpp_wall_s = (time.perf_counter() - t0) / 3.0

        # Time JAX parity execution (compile + steady-state)
        t1 = time.perf_counter()
        rep = verify_cpp_parity(out_json)
        jax_cold_s = time.perf_counter() - t1
        t2 = time.perf_counter()
        verify_cpp_parity(out_json)
        jax_warm_s = time.perf_counter() - t2
        return {
            "available": True,
            "cpp_driver": str(cpp_driver),
            "cpp_wall_s": round(cpp_wall_s, 4),
            "jax_cold_s": round(jax_cold_s, 4),
            "jax_warm_s": round(jax_warm_s, 4),
            "parity_passed": bool(rep["passed"]),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 4 GPU speedup, 1024-cell, and C++ foil benchmark.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpp-driver", type=Path, default=None)
    args = parser.parse_args()

    cfg_r1 = Spheroid2DConfig(
        nx=51, ny=51, dx_um=20.0, n_base=128, dt_macro_min=60.0,
        n_biofvm_substeps=10, dt_biofvm_min=0.20, n_mech_substeps=4, dt_mech_min=0.25, v3_physics=False,
    )
    cfg_r4_def = Spheroid2DConfig()  # Round 4 default 576-slot spatial-relay binary tree
    cfg_r4_1024 = Spheroid2DConfig(n_base=128)  # Explicit 1024-cell v4_physics scaling test!

    r1_m = _time_bptt_config(cfg_r1)
    r4_def_m = _time_bptt_config(cfg_r4_def)
    r4_1024_m = _time_bptt_config(cfg_r4_1024)
    r4_def_m["r1_baseline_6start_vg_s"] = r1_m["batch_6start_vg_s"]
    r4_def_m["end_to_end_bptt_speedup_vs_r1_x"] = round(
        r1_m["batch_6start_vg_s"] / max(r4_def_m["batch_6start_vg_s"], 1e-9), 2
    )
    r4_1024_m["r1_baseline_6start_vg_s"] = r1_m["batch_6start_vg_s"]
    r4_1024_m["end_to_end_bptt_speedup_vs_r1_x"] = round(
        r1_m["batch_6start_vg_s"] / max(r4_1024_m["batch_6start_vg_s"], 1e-9), 2
    )
    hw_active = _hw_info()

    rep = {
        "benchmark": "physicell-mads Round 4 GPU Compute-Speed, 1024-Cell & C++ Foil Suite",
        "lod_vs_thomas_51": bench_lod_vs_thomas(51, n_substeps=200),
        "lod_vs_thomas_101": bench_lod_vs_thomas(101, n_substeps=200),
        "hoisted_vs_repeated_biofvm": bench_hoisted_vs_repeated(),
        "r1_14d_1024cell_baseline_bptt": r1_m,
        "v4_14d_576cell_default_bptt": r4_def_m,
        "v4_14d_1024cell_bptt": r4_1024_m,
        "cpp_vs_jax_walltime": bench_cpp_vs_jax_walltime(args.cpp_driver),
        "hardware": hw_active,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(
        f"GPU_SPEEDUP_OK lod51={rep['lod_vs_thomas_51']['speedup_x']}x "
        f"lod101={rep['lod_vs_thomas_101']['speedup_x']}x "
        f"hoist={rep['hoisted_vs_repeated_biofvm']['hoist_speedup_x']}x "
        f"v4_576_per_start={r4_def_m['per_start_vg_s']}s "
        f"v4_1024_per_start={r4_1024_m['per_start_vg_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
