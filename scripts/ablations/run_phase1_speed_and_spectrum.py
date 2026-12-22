"""Phase 1 GPU Job A: Exp S1 (Hard vs Smooth AD), Exp S2 (Same-GPU CMA-ES), Exp S3 (Scaling), Exp D3 (Spectra)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp

from physicell_mads.ablations.control_and_stress import run_exp_d3_spectrum_and_twin
from physicell_mads.ablations.speed_and_baselines import (
    run_exp_s1_hard_vs_smooth_and_timing,
    run_exp_s2_cmaes_vs_gradients,
    run_exp_s3_scaling_curves,
)
from physicell_mads.browning_data import DEFAULT_BROWNING_CSV, load_rmi_split, summarize_by_day
from physicell_mads.cancer_immune_2d import CancerImmune2DConfig
from physicell_mads.spheroid_2d import Spheroid2DConfig, Spheroid2DParams, pack_unconstrained

jax.config.update("jax_enable_x64", True)


def _load_frozen_map_theta(building_json: Path) -> jax.Array:
    d = json.loads(building_json.read_text(encoding="utf-8"))
    pm = d["physicell_mads_params"]
    p = Spheroid2DParams(
        prolif_rate_per_min=jnp.asarray(pm["prolif_rate_per_min"], dtype=jnp.float64),
        o2_uptake_live_per_min=jnp.asarray(pm["o2_uptake_live_per_min"], dtype=jnp.float64),
        o2_arrest_gap_mmhg=jnp.asarray(
            pm["o2_prolif_threshold_mmhg"] - pm["o2_necrosis_threshold_mmhg"], dtype=jnp.float64
        ),
        necrosis_rate_per_min=jnp.asarray(pm["necrosis_rate_per_min"], dtype=jnp.float64),
        necrosis_clearance_per_min=jnp.asarray(pm["necrosis_clearance_per_min"], dtype=jnp.float64),
    )
    return pack_unconstrained(p)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Job A: Exp S1, S2, S3, D3.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_BROWNING_CSV)
    parser.add_argument("--building-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    b_sum = summarize_by_day(load_rmi_split("building", path=args.csv))
    th_map = _load_frozen_map_theta(args.building_json)

    if args.smoke:
        sph_cfg = Spheroid2DConfig(
            nx=33, ny=33, dx_um=64.0, n_base=16, dt_macro_min=360.0, n_biofvm_substeps=6, n_mech_substeps=3
        )
        oz_cfg = CancerImmune2DConfig(
            nx=35, ny=35, n_tumour=128, n_immune=32, dt_macro_min=360.0, pre_immune_days=4.0, immune_days=4.0
        )
        s1 = run_exp_s1_hard_vs_smooth_and_timing(sph_cfg, oz_cfg, b_sum, n_probes=3)
        s2 = run_exp_s2_cmaes_vs_gradients(
            sph_cfg,
            oz_cfg,
            b_sum,
            browning_n_starts=2,
            browning_trlm_steps=4,
            ozik_n_starts=2,
            ozik_adam_steps=4,
            max_wall_cap_s=15.0,
        )
        s3 = run_exp_s3_scaling_curves(horizons_days=(2.0, 4.0), n_bases=(16, 32))
        d3 = run_exp_d3_spectrum_and_twin(sph_cfg, oz_cfg, b_sum, th_map, n_twin_starts=2, n_twin_steps=4)
    else:
        sph_cfg = Spheroid2DConfig()
        oz_cfg = CancerImmune2DConfig()
        print("=== RUNNING EXP S1 (HARD VS SMOOTH AD + TIMING) ===", flush=True)
        s1 = run_exp_s1_hard_vs_smooth_and_timing(sph_cfg, oz_cfg, b_sum, n_probes=12)
        (args.out_dir / "exp_s1_hard_vs_smooth.json").write_text(json.dumps(s1, indent=2), encoding="utf-8")
        b_al = s1["browning_5d"]["gradient_alignment"]
        o_al = s1["ozik_6d"]["gradient_alignment"]
        print(
            f"EXP_S1_OK b_sm={b_al['smooth_ad_vs_smooth_fd_mean_cosine']} "
            f"b_hd={b_al['hard_ad_vs_hard_fd_mean_cosine']} "
            f"o_sm={o_al['smooth_ad_vs_smooth_fd_mean_cosine']} "
            f"o_hd={o_al['hard_ad_vs_hard_fd_mean_cosine']}",
            flush=True,
        )

        print("=== RUNNING EXP D3 (JACOBIAN SPECTRA + 6-START TWIN) ===", flush=True)
        d3 = run_exp_d3_spectrum_and_twin(sph_cfg, oz_cfg, b_sum, th_map, n_twin_starts=6, n_twin_steps=40)
        (args.out_dir / "exp_d3_spectrum_and_twin.json").write_text(json.dumps(d3, indent=2), encoding="utf-8")
        b_cond = d3["browning_5d_spectrum_unconstrained"]["condition_number"]
        t_med = d3["browning_6start_noiseless_twin"]["median_recovered_nrmse"]
        print(f"EXP_D3_OK browning_cond={b_cond} twin_med={t_med:.6f}", flush=True)

        print("=== RUNNING EXP S3 (HORIZON & CELL-COUNT SCALING) ===", flush=True)
        s3 = run_exp_s3_scaling_curves(horizons_days=(2.0, 4.0, 7.0, 14.0, 21.0, 28.0), n_bases=(18, 36, 72, 128, 256))
        (args.out_dir / "exp_s3_scaling_curves.json").write_text(json.dumps(s3, indent=2), encoding="utf-8")
        nh = len(s3["horizon_scaling_576_cells"])
        nc = len(s3["cell_count_scaling_14_days"])
        print(f"EXP_S3_OK n_horizons={nh} n_cells={nc}", flush=True)

        print("=== RUNNING EXP S2 (SAME-GPU CMA-ES VS TR-LM/ADAM AT 1x/3x/10x) ===", flush=True)
        s2 = run_exp_s2_cmaes_vs_gradients(
            sph_cfg,
            oz_cfg,
            b_sum,
            browning_n_starts=6,
            browning_trlm_steps=45,
            ozik_n_starts=8,
            ozik_adam_steps=40,
            max_wall_cap_s=260.0,
        )
        (args.out_dir / "exp_s2_cmaes_vs_grad.json").write_text(json.dumps(s2, indent=2), encoding="utf-8")
        b_min = s2["browning_5d"]["gradient_min_best_loss"]
        o_evd = s2["ozik_6d"]["gradient_hard_evasion_start0_best_live"]
        print(f"EXP_S2_OK browning_grad={b_min:.5f} ozik_grad_evade={o_evd}", flush=True)
        return

    (args.out_dir / "exp_s1_hard_vs_smooth.json").write_text(json.dumps(s1, indent=2), encoding="utf-8")
    (args.out_dir / "exp_s2_cmaes_vs_grad.json").write_text(json.dumps(s2, indent=2), encoding="utf-8")
    (args.out_dir / "exp_s3_scaling_curves.json").write_text(json.dumps(s3, indent=2), encoding="utf-8")
    (args.out_dir / "exp_d3_spectrum_and_twin.json").write_text(json.dumps(d3, indent=2), encoding="utf-8")
    print("PHASE1_JOB_A_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()
