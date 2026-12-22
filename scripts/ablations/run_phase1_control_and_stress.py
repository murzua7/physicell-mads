"""Phase 1 GPU Job C: Exp D1 (Dynamic Therapy u(t)) and Exp D2 (Reverse Stress Test)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax

from physicell_mads.ablations.control_and_stress import (
    run_exp_d1_dynamic_therapy,
    run_exp_d2_reverse_stress_test,
)
from physicell_mads.cancer_immune_2d import CancerImmune2DConfig

jax.config.update("jax_enable_x64", True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Job C: Exp D1 and Exp D2.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        oz_cfg = CancerImmune2DConfig(
            nx=35, ny=35, n_tumour=128, n_immune=32, dt_macro_min=360.0, pre_immune_days=4.0, immune_days=4.0
        )
        d1 = run_exp_d1_dynamic_therapy(oz_cfg, n_bins=8, u_budget=0.40, n_steps=5)
        d2 = run_exp_d2_reverse_stress_test(oz_cfg, relapse_target_live=900.0, n_steps=5)
    else:
        oz_cfg = CancerImmune2DConfig()
        print("=== RUNNING EXP D1 (DYNAMIC 7-DAY THERAPY SCHEDULE u(t)) ===", flush=True)
        d1 = run_exp_d1_dynamic_therapy(oz_cfg, n_bins=14, u_budget=0.40, n_steps=55, lr=0.35)
        (args.out_dir / "exp_d1_dynamic_therapy.json").write_text(json.dumps(d1, indent=2), encoding="utf-8")
        print(
            f"EXP_D1_OK flat={d1['schedules']['constant_flat_equal_dose']['day21_live_tumour']:.2f} "
            f"opt={d1['schedules']['gradient_optimal_equal_dose']['day21_live_tumour']:.2f} "
            f"red={d1['equal_dose_tumour_reduction_vs_flat_pct']:.1f}%",
            flush=True,
        )

        print("=== RUNNING EXP D2 (BIOLOGICAL REVERSE STRESS TEST) ===", flush=True)
        d2 = run_exp_d2_reverse_stress_test(oz_cfg, relapse_target_live=900.0, n_steps=65, lr=0.14)
        (args.out_dir / "exp_d2_reverse_stress.json").write_text(json.dumps(d2, indent=2), encoding="utf-8")
        print(
            f"EXP_D2_OK unif_norm={d2['uniform_shock']['l2_norm']:.4f} "
            f"opt_norm={d2['gradient_minimal_shock']['l2_norm']:.4f} "
            f"red={d2['gradient_minimal_shock']['shock_norm_reduction_vs_uniform_pct']:.1f}% "
            f"dom={d2['gradient_minimal_shock']['dominant_escape_channel']}",
            flush=True,
        )
        return

    (args.out_dir / "exp_d1_dynamic_therapy.json").write_text(json.dumps(d1, indent=2), encoding="utf-8")
    (args.out_dir / "exp_d2_reverse_stress.json").write_text(json.dumps(d2, indent=2), encoding="utf-8")
    print("PHASE1_JOB_C_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()
