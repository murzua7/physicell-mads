"""Phase 1 GPU Job B: Exp C1, C2, C3, C4 confinement/neural/audit + Exp F2 black-box foils."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from physicell_mads.ablations.confinement import (
    run_exp_c1_historical_confinement,
    run_exp_c2_counterfactual_confinement,
    run_exp_c3_neural_tier3,
    run_exp_c4_multistart_audit,
)
from physicell_mads.ablations.speed_and_baselines import fit_blackbox_foils_building
from physicell_mads.browning_data import DEFAULT_BROWNING_CSV, DaySummary, load_rmi_split, summarize_by_day
from physicell_mads.cancer_immune_2d import CancerImmune2DConfig
from physicell_mads.spheroid_2d import Spheroid2DConfig, Spheroid2DParams, default_spheroid_params, pack_unconstrained
from physicell_mads.synthetic_gate import simulate_outside_menu_two_species_truth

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


def _make_synth_summaries(
    cfg: Spheroid2DConfig, r_init: float, days: tuple[int, ...], seed: int
) -> tuple[DaySummary, ...]:
    total_days = float(days[-1] - days[0])
    r_tr, phi_tr, eta_tr = simulate_outside_menu_two_species_truth(cfg, r_init, total_days)
    rng = np.random.default_rng(seed)
    out = []
    for d in days:
        idx = round((d - days[0]) * 24.0 * 60.0 / cfg.dt_macro_min)
        r_v = float(r_tr[idx]) + (0.0 if d == days[0] else float(rng.normal(0.0, 5.0)))
        p_v = float(np.clip(phi_tr[idx] + (0.0 if d == days[0] else float(rng.normal(0.0, 0.015))), 0.0, 0.98))
        e_v = float(np.clip(eta_tr[idx] + (0.0 if d == days[0] else float(rng.normal(0.0, 0.015))), 0.0, p_v))
        out.append(DaySummary("synth", round(r_init), d, 15, max(r_v, 50.0), p_v, e_v, 8.0, 0.02, 0.02))
    return tuple(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Job B: Exp C1, C2, C3, C4, F2 black-box foils.")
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
        synth_tr = _make_synth_summaries(sph_cfg, 217.0, (4, 7, 10, 14), seed=1)
        synth_oos = _make_synth_summaries(sph_cfg, 165.0, (4, 7, 10, 14), seed=2)
        c1 = run_exp_c1_historical_confinement(
            sph_cfg, b_sum, th_map, synth_train_summary=synth_tr, synth_oos_summary=synth_oos, n_unlocked_steps=4
        )
        c2 = run_exp_c2_counterfactual_confinement(oz_cfg, n_steps=5)
        c3 = run_exp_c3_neural_tier3(
            sph_cfg, b_sum, th_map, synth_train_summary=synth_tr, synth_oos_summary=synth_oos, n_steps=4
        )
        c4 = run_exp_c4_multistart_audit(
            sph_cfg, oz_cfg, b_sum, np.stack([np.asarray(th_map)] * 2), n_ozik_starts=2, n_ozik_steps=3
        )
        f2 = fit_blackbox_foils_building(
            b_sum, synth_train_summary=synth_tr, synth_oos_summary=synth_oos, n_seeds=2, n_steps=30
        )
    else:
        sph_cfg = Spheroid2DConfig()
        oz_cfg = CancerImmune2DConfig()
        synth_tr = _make_synth_summaries(sph_cfg, 217.0, (4, 6, 8, 10, 12, 14, 16, 18), seed=2026)
        synth_oos = _make_synth_summaries(sph_cfg, 165.0, (4, 6, 8, 10, 12, 14, 16, 18), seed=2027)

        print("=== RUNNING EXP C2 (COUNTERFACTUAL OZIK CONFINEMENT — TABLE 6 TWIN) ===", flush=True)
        c2 = run_exp_c2_counterfactual_confinement(oz_cfg, n_steps=80, lr=0.22, lambda_tox=4.5)
        (args.out_dir / "exp_c2_counterfactual_confinement.json").write_text(json.dumps(c2, indent=2), encoding="utf-8")
        for rname, rdat in c2["regimes"].items():
            print(
                f"EXP_C2 {rname}: perc_live={rdat['perceived_day21_live_tumour']:.2f} "
                f"true_live={rdat['true_conserved_day21_live_tumour']:.2f} "
                f"understate={rdat['loss_understatement_pct']:.1f}% relapsed={rdat['relapse_vs_confined']}",
                flush=True,
            )

        print("=== RUNNING EXP C1 (BROWNING HISTORICAL CONFINEMENT — TABLE 5 TWIN) ===", flush=True)
        c1 = run_exp_c1_historical_confinement(
            sph_cfg, b_sum, th_map, synth_train_summary=synth_tr, synth_oos_summary=synth_oos, n_unlocked_steps=35
        )
        (args.out_dir / "exp_c1_historical_confinement.json").write_text(json.dumps(c1, indent=2), encoding="utf-8")
        print(
            f"EXP_C1_OK conf={c1['regimes']['confined_mads']['building_metrics']['composite_nrmse']:.5f} "
            f"unl_tau={c1['regimes']['unlocked_temp']['tau_o2_drift_factor']}x "
            f"unc_build={c1['regimes']['unconfined_corrector']['building_metrics']['composite_nrmse']:.5f} "
            f"unc_gap={c1['regimes']['unconfined_corrector']['max_implied_tier0_biomass_gap']:.4f}",
            flush=True,
        )

        print("=== RUNNING EXP C3 (NEURAL TIER-3 CLOSURE INSIDE CLOSED TIER-0) ===", flush=True)
        c3 = run_exp_c3_neural_tier3(
            sph_cfg, b_sum, th_map, synth_train_summary=synth_tr, synth_oos_summary=synth_oos, n_steps=50, lr=0.015
        )
        (args.out_dir / "exp_c3_neural_tier3.json").write_text(json.dumps(c3, indent=2), encoding="utf-8")
        print(
            f"EXP_C3_OK nest={c3['zero_init_nesting_max_diff']:.2e} "
            f"build={c3['building']['metrics']['composite_nrmse']:.5f} "
            f"lin={c3['building']['max_rel_lineage_residual']:.2e}",
            flush=True,
        )

        print("=== RUNNING EXP C4 (UNIFIED MULTI-START TIER-0 & TIER-2 AUDIT) ===", flush=True)
        base_d = np.asarray(pack_unconstrained(default_spheroid_params()), dtype=np.float64)
        # Re-audit around the 6 converged Building starts (MAP + 5 slight start perturbations converged)
        b_thetas = np.stack(
            [
                np.asarray(th_map, dtype=np.float64),
                np.asarray(th_map, dtype=np.float64) + np.array([0.04, -0.03, 0.05, -0.04, 0.10]),
                np.asarray(th_map, dtype=np.float64) + np.array([-0.03, 0.04, -0.05, 0.03, -0.10]),
                np.asarray(th_map, dtype=np.float64) + np.array([0.02, 0.02, 0.03, -0.02, 0.05]),
                np.asarray(th_map, dtype=np.float64) + np.array([-0.02, -0.02, -0.03, 0.02, -0.05]),
                0.85 * np.asarray(th_map, dtype=np.float64) + 0.15 * base_d,
            ],
            axis=0,
        )
        c4 = run_exp_c4_multistart_audit(sph_cfg, oz_cfg, b_sum, b_thetas, n_ozik_starts=8, n_ozik_steps=35)
        (args.out_dir / "exp_c4_multistart_audit.json").write_text(json.dumps(c4, indent=2), encoding="utf-8")
        print(f"EXP_C4_OK all_pass={c4['summary']['all_tier0_and_tier2_passed']}", flush=True)

        print("=== RUNNING EXP F2 PRE-FREEZE BLACK-BOX NEURAL ODE & GRU-RNN TRAINING ===", flush=True)
        f2 = fit_blackbox_foils_building(
            b_sum, synth_train_summary=synth_tr, synth_oos_summary=synth_oos, n_seeds=10, n_steps=500, lr=0.015
        )
        (args.out_dir / "exp_f2_blackbox_pre_freeze.json").write_text(json.dumps(f2, indent=2), encoding="utf-8")
        ode_nrmse = f2["building"]["neural_ode_10seed"]["ensemble_mean_metrics"]["composite_nrmse"]
        gru_nrmse = f2["building"]["gru_rnn_10seed"]["ensemble_mean_metrics"]["composite_nrmse"]
        print(f"EXP_F2_PRE_OK ode_build={ode_nrmse:.5f} gru_build={gru_nrmse:.5f}", flush=True)
        return

    (args.out_dir / "exp_c1_historical_confinement.json").write_text(json.dumps(c1, indent=2), encoding="utf-8")
    (args.out_dir / "exp_c2_counterfactual_confinement.json").write_text(json.dumps(c2, indent=2), encoding="utf-8")
    (args.out_dir / "exp_c3_neural_tier3.json").write_text(json.dumps(c3, indent=2), encoding="utf-8")
    (args.out_dir / "exp_c4_multistart_audit.json").write_text(json.dumps(c4, indent=2), encoding="utf-8")
    (args.out_dir / "exp_f2_blackbox_pre_freeze.json").write_text(json.dumps(f2, indent=2), encoding="utf-8")
    print("PHASE1_JOB_B_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()
