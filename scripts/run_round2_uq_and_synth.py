"""Round 2/3 runner: Matched-Resolution HMC UQ + Hard-Gated Synthetic Gate + Checking Evaluation.

Reads the calibrated Building parameters & exact discretization config from ``--building-json``, runs:
1. Matched-resolution MAP polish + Gauss-Newton Laplace + parallel dual-averaged HMC on Browning
   (2021) WM983b IC=5000 Building data -> ``browning_uq_hmc.json``.
2. Upgraded 21-day high-uptake necrotic RMI Synthetic Outside-Menu Recovery Gate ->
   ``synthetic_outside_menu_gate.json``.
3. Optional pre-registered zero-refit Checking evaluation (WM983b IC=2500 Days 4..21 + Day-21
   Phase-4 diagnostics) with physically bounded empirical-quantile 95% predictive envelopes.
   HARD-ABORTS loudly if the synthetic outside-menu gate fails!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from physicell_mads.browning_data import (
    DEFAULT_BROWNING_CSV,
    load_rmi_split,
    score_spheroid_rmse,
    summarize_by_day,
)
from physicell_mads.greenspan_baseline import (
    GreenspanParams,
    simulate_greenspan_trajectory,
)
from physicell_mads.spheroid_2d import (
    Spheroid2DConfig,
    Spheroid2DParams,
    pack_unconstrained,
    simulate_spheroid_2d,
    unpack_unconstrained,
)
from physicell_mads.synthetic_gate import run_synthetic_outside_menu_gate
from physicell_mads.uncertainty import run_laplace_and_hmc_uq

jax.config.update("jax_enable_x64", True)


def _params_from_building_json(bdata: dict[str, Any]) -> Spheroid2DParams:
    p = bdata["physicell_mads_params"]
    return Spheroid2DParams(
        prolif_rate_per_min=jnp.asarray(p["prolif_rate_per_min"], dtype=jnp.float64),
        o2_uptake_live_per_min=jnp.asarray(p["o2_uptake_live_per_min"], dtype=jnp.float64),
        o2_arrest_gap_mmhg=jnp.asarray(
            p["o2_prolif_threshold_mmhg"] - p["o2_necrosis_threshold_mmhg"], dtype=jnp.float64
        ),
        necrosis_rate_per_min=jnp.asarray(p["necrosis_rate_per_min"], dtype=jnp.float64),
        necrosis_clearance_per_min=jnp.asarray(p["necrosis_clearance_per_min"], dtype=jnp.float64),
    )


def assert_synthetic_gate_passed(synth_rep: dict[str, Any]) -> None:
    """RMI hard-abort guard: Checking evaluation is strictly forbidden if synthetic gate fails."""
    if not bool(synth_rep.get("passed", False)):
        raise RuntimeError(
            "RMI HARD ABORT: Refusing Checking evaluation because synthetic outside-menu gate failed!"
        )


def _config_from_building_json(bdata: dict[str, Any]) -> Spheroid2DConfig:
    c = bdata.get("config", {})
    return Spheroid2DConfig(
        nx=int(c.get("nx", 65)),
        ny=int(c.get("ny", 65)),
        dx_um=float(c.get("dx_um", 32.0)),
        n_base=int(c.get("n_base", 72)),
        dt_macro_min=float(c.get("dt_macro_min", 180.0)),
        n_biofvm_substeps=int(c.get("n_biofvm_substeps", 20)),
        dt_biofvm_min=float(c.get("dt_biofvm_min", 0.06)),
        n_mech_substeps=int(c.get("n_mech_substeps", 8)),
        dt_mech_min=float(c.get("dt_mech_min", 1.0)),
        v3_physics=bool(c.get("v3_physics", True)),
        fixed_r_parcel_um=float(c.get("fixed_r_parcel_um", 18.0)),
    )


def _posterior_predictive_coverage(
    theta_samples: np.ndarray,
    cfg: Spheroid2DConfig,
    summary,
    *,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute physically bounded empirical-quantile 95% posterior predictive envelopes."""
    days = np.array([float(s.day) for s in summary], dtype=np.float64)
    t_init = float(days[0])
    total_days = float(days[-1] - t_init)
    step_idx = jnp.asarray(
        np.rint((days - t_init) * 24.0 * 60.0 / cfg.dt_macro_min).astype(np.int32), dtype=jnp.int32
    )
    r_init = float(summary[0].mean_r_um)
    init_phi = float(summary[0].mean_phi)
    init_eta = float(summary[0].mean_eta)

    def rollout_one(th: jax.Array):
        _, o = simulate_spheroid_2d(
            unpack_unconstrained(th),
            cfg,
            r_init_um=r_init,
            total_days=total_days,
            init_phi=init_phi,
            init_eta=init_eta,
            use_remat=False,
        )
        return o.r_area_um[step_idx], o.phi[step_idx], o.eta[step_idx]

    # Chunk rollouts by exact 16-wide batches (pad final tail so XLA compiles ONE shape!)
    vmap_roll = jax.jit(jax.vmap(rollout_one))
    n_s = len(theta_samples)
    r_list, p_list, e_list = [], [], []
    chunk = 16
    for i in range(0, n_s, chunk):
        sl = theta_samples[i : i + chunk]
        valid = len(sl)
        if valid < chunk:
            pad = np.repeat(sl[-1:], chunk - valid, axis=0)
            sl_pad = np.concatenate([sl, pad], axis=0)
        else:
            sl_pad = sl
        th_c = jnp.asarray(sl_pad, dtype=jnp.float64)
        rc, pc, ec = vmap_roll(th_c)
        r_list.append(np.asarray(rc[:valid], dtype=np.float64))
        p_list.append(np.asarray(pc[:valid], dtype=np.float64))
        e_list.append(np.asarray(ec[:valid], dtype=np.float64))
    r_np = np.concatenate(r_list, axis=0)
    phi_np = np.concatenate(p_list, axis=0)
    eta_np = np.concatenate(e_list, axis=0)

    obs_r = np.array([s.mean_r_um for s in summary], dtype=np.float64)
    obs_phi = np.array([s.mean_phi for s in summary], dtype=np.float64)
    obs_eta = np.array([s.mean_eta for s in summary], dtype=np.float64)
    std_r = np.array([max(s.std_r_um, 6.0) for s in summary], dtype=np.float64)
    std_phi = np.array([max(s.std_phi, 0.025) for s in summary], dtype=np.float64)
    std_eta = np.array([max(s.std_eta, 0.025) for s in summary], dtype=np.float64)

    rng = np.random.default_rng(seed)

    def cov_stats(
        draws: np.ndarray,
        obs: np.ndarray,
        emp_sd: np.ndarray,
        *,
        lo_bound: float,
        hi_bound: float | None,
    ) -> dict[str, Any]:
        # Sample 16 empirical biological replicates per parameter draw -> smooth bounded 95% quantiles
        rep = np.repeat(draws, 16, axis=0)
        noisy = rep + rng.normal(0.0, emp_sd[None, :], size=rep.shape)
        noisy = np.maximum(noisy, lo_bound)
        if hi_bound is not None:
            noisy = np.minimum(noisy, hi_bound)
        mu = np.mean(draws, axis=0)
        param_sd = np.std(draws, axis=0, ddof=1)
        lo = np.percentile(noisy, 2.5, axis=0)
        hi = np.percentile(noisy, 97.5, axis=0)
        covered = (obs >= lo) & (obs <= hi)
        return {
            "mean": mu.tolist(),
            "param_sd": param_sd.tolist(),
            "pred95_lo": lo.tolist(),
            "pred95_hi": hi.tolist(),
            "days_covered": int(np.sum(covered)),
            "n_days": len(obs),
            "coverage_rate": float(np.mean(covered)),
        }

    return {
        "r_um": cov_stats(r_np, obs_r, std_r, lo_bound=0.0, hi_bound=None),
        "phi": cov_stats(phi_np, obs_phi, std_phi, lo_bound=0.0, hi_bound=1.0),
        "eta": cov_stats(eta_np, obs_eta, std_eta, lo_bound=0.0, hi_bound=1.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Matched-Resolution HMC UQ + Hard-Gated Synthetic + Checking.")
    parser.add_argument("--building-json", type=Path, required=True)
    parser.add_argument("--csv", type=Path, default=DEFAULT_BROWNING_CSV)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-chains", type=int, default=24)
    parser.add_argument("--n-warmup", type=int, default=48)
    parser.add_argument("--n-draws", type=int, default=110)
    parser.add_argument("--n-leapfrog", type=int, default=2)
    parser.add_argument("--n-mh-steps", type=int, default=64)
    parser.add_argument("--target-accept", type=float, default=0.92)
    parser.add_argument("--look-index", type=int, default=2)
    parser.add_argument("--skip-synth", action="store_true", help="Skip synthetic gate (pure-Building UQ pass only).")
    parser.add_argument("--eval-checking", action="store_true")
    args = parser.parse_args()

    if args.skip_synth and args.eval_checking:
        raise RuntimeError("RMI HARD ABORT: --eval-checking cannot be combined with --skip-synth!")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bdata = json.loads(args.building_json.read_text(encoding="utf-8"))
    map_params = _params_from_building_json(bdata)
    theta_map = np.asarray(pack_unconstrained(map_params), dtype=np.float64)

    # EXACT same discretization & physics config as Building calibration (ZERO resolution mismatch!)
    cfg_matched = _config_from_building_json(bdata)

    building = load_rmi_split("building", path=args.csv)
    b_sum = summarize_by_day(building)

    # 1. RMI Synthetic Outside-Menu 21-Day Multi-Seed Recovery Gate FIRST (hard-gates Checking!)
    synth_rep: dict[str, Any] = {"passed": False}
    if not args.skip_synth:
        t1 = time.perf_counter()
        synth_rep = run_synthetic_outside_menu_gate(
            n_base=cfg_matched.n_base, dt_macro_min=cfg_matched.dt_macro_min, n_opt_steps=35, nx=cfg_matched.nx
        )
        synth_rep["elapsed_s"] = round(time.perf_counter() - t1, 2)
        (args.out_dir / "synthetic_outside_menu_gate.json").write_text(
            json.dumps(synth_rep, indent=2), encoding="utf-8"
        )
        print(
            f"SYNTH_GATE_OK passed={synth_rep['passed']} "
            f"in_menu={synth_rep['in_menu_recovery']['metrics']['composite_nrmse']:.4f} "
            f"oos={synth_rep['physicell_mads_zero_refit_oos']['composite_nrmse']:.4f} "
            f"greenspan_oos={synth_rep['greenspan_1972_zero_refit_oos']['composite_nrmse']:.4f} "
            f"max_m={synth_rep['max_cell_mass']:.2f} elapsed_s={synth_rep['elapsed_s']}",
            flush=True,
        )

    # 2. Matched-Resolution Dense-Covariance On-Device Scan HMC UQ on Building
    t0 = time.perf_counter()
    uq_rep = run_laplace_and_hmc_uq(
        theta_map,
        cfg_matched,
        b_sum,
        n_chains=args.n_chains,
        n_warmup=args.n_warmup,
        n_draws=args.n_draws,
        n_leapfrog=args.n_leapfrog,
        n_mh_steps=args.n_mh_steps,
        polish_map_steps=50,
        target_accept=args.target_accept,
    )
    uq_rep["elapsed_s"] = round(time.perf_counter() - t0, 2)
    uq_rep["matched_config"] = bdata.get("config", {})
    samples = np.asarray(uq_rep["posterior_theta_draws_sample"], dtype=np.float64)
    uq_rep["building_predictive_95"] = _posterior_predictive_coverage(samples, cfg_matched, b_sum)
    (args.out_dir / "browning_uq_hmc.json").write_text(json.dumps(uq_rep, indent=2), encoding="utf-8")
    print(
        f"UQ_HMC_OK max_rhat={uq_rep['max_rhat']:.4f} min_ess={uq_rep['min_bulk_ess']:.1f} "
        f"div={uq_rep['divergences']} nan_g={uq_rep['non_finite_grad_count']} elapsed_s={uq_rep['elapsed_s']}",
        flush=True,
    )

    # 3. Optional Pre-Registered Checking Evaluation (HARD-GATED on passing synthetic gate!)
    if args.eval_checking:
        assert_synthetic_gate_passed(synth_rep)

        checking = load_rmi_split("checking", path=args.csv)
        c_sum = summarize_by_day(checking)
        c_days = np.array([float(s.day) for s in c_sum], dtype=np.float64)
        t_init = float(c_days[0])
        total_days = float(c_days[-1] - t_init)
        step_idx = np.rint((c_days - t_init) * 24.0 * 60.0 / cfg_matched.dt_macro_min).astype(np.int32)

        _, obs_c = simulate_spheroid_2d(
            map_params,
            cfg_matched,
            r_init_um=float(c_sum[0].mean_r_um),
            total_days=total_days,
            init_phi=float(c_sum[0].mean_phi),
            init_eta=float(c_sum[0].mean_eta),
            use_remat=False,
        )
        p_r = np.asarray(obs_c.r_area_um[step_idx], dtype=np.float64)
        p_sp = np.asarray(obs_c.r_spatial_um[step_idx], dtype=np.float64)
        p_phi = np.asarray(obs_c.phi[step_idx], dtype=np.float64)
        p_eta = np.asarray(obs_c.eta[step_idx], dtype=np.float64)
        p_metrics = score_spheroid_rmse(p_r, p_phi, p_eta, c_sum)

        gp_dict = bdata["building_wm983b_ic5000"]["greenspan_1972_rival"]["params"]
        g_params = GreenspanParams(**gp_dict)
        gr_r, gr_phi, gr_eta = simulate_greenspan_trajectory(
            g_params, float(c_sum[0].mean_r_um), t_init, c_days
        )
        g_metrics = score_spheroid_rmse(gr_r, gr_phi, gr_eta, c_sum)

        # Also evaluate checking_phase4_diag (WM983b IC=5000 Day 21, n=31) using zero-refit Building continuation!
        p4_recs = load_rmi_split("checking_phase4_diag", path=args.csv)
        p4_sum = summarize_by_day(p4_recs)
        p4_day = float(p4_sum[0].day)
        b_days = np.array([float(s.day) for s in b_sum], dtype=np.float64)
        b_total_p4 = float(p4_day - b_days[0])
        _, obs_p4 = simulate_spheroid_2d(
            map_params,
            cfg_matched,
            r_init_um=float(b_sum[0].mean_r_um),
            total_days=b_total_p4,
            init_phi=float(b_sum[0].mean_phi),
            init_eta=float(b_sum[0].mean_eta),
            use_remat=False,
        )
        gr_p4_r, gr_p4_phi, gr_p4_eta = simulate_greenspan_trajectory(
            g_params, float(b_sum[0].mean_r_um), float(b_days[0]), np.array([b_days[0], p4_day])
        )
        p4_diag = {
            "split": "checking_phase4_diag_wm983b_ic5000_day21",
            "n_spheroids": len(p4_recs),
            "day": int(p4_day),
            "observed": {
                "r_um": float(p4_sum[0].mean_r_um),
                "phi": float(p4_sum[0].mean_phi),
                "eta": float(p4_sum[0].mean_eta),
            },
            "physicell_mads": {
                "r_area_um": float(obs_p4.r_area_um[-1]),
                "phi": float(obs_p4.phi[-1]),
                "eta": float(obs_p4.eta[-1]),
                "max_cell_mass": float(jnp.max(obs_p4.max_cell_mass)),
            },
            "greenspan_1972_rival": {
                "r_um": float(gr_p4_r[-1]),
                "phi": float(gr_p4_phi[-1]),
                "eta": float(gr_p4_eta[-1]),
            },
        }

        chk_pred_95 = _posterior_predictive_coverage(samples, cfg_matched, c_sum)
        chk_rep = {
            "look_index": args.look_index,
            "rmi_tag": "sighted" if args.look_index >= 2 else "blind",
            "split": "checking_wm983b_ic2500_days_4_21",
            "n_spheroids": len(checking),
            "zero_refit": True,
            "locked_splits_opened": False,
            "days": [int(s.day) for s in c_sum],
            "observed": {
                "r_um": [s.mean_r_um for s in c_sum],
                "phi": [s.mean_phi for s in c_sum],
                "eta": [s.mean_eta for s in c_sum],
            },
            "physicell_mads": {
                "metrics": p_metrics,
                "predictions": {
                    "r_area_um": p_r.tolist(),
                    "r_spatial_um": p_sp.tolist(),
                    "phi": p_phi.tolist(),
                    "eta": p_eta.tolist(),
                    "packing_ratio_final": float(p_sp[-1] / max(p_r[-1], 1e-6)),
                    "max_lineage_residual": float(jnp.max(obs_c.lineage_residual)),
                    "max_rel_lineage_residual": float(jnp.max(obs_c.rel_lineage_residual)),
                    "max_o2_ledger_residual": float(jnp.max(obs_c.o2_ledger_residual)),
                    "max_cell_mass": float(jnp.max(obs_c.max_cell_mass)),
                },
                "predictive_95": chk_pred_95,
            },
            "greenspan_1972_rival": {
                "metrics": g_metrics,
                "predictions": {"r_um": gr_r.tolist(), "phi": gr_phi.tolist(), "eta": gr_eta.tolist()},
            },
            "checking_phase4_diag": p4_diag,
        }
        out_chk = args.out_dir / f"browning_checking_look{args.look_index}.json"
        out_chk.write_text(json.dumps(chk_rep, indent=2), encoding="utf-8")
        print(
            f"CHECKING_LOOK{args.look_index}_OK physicell_nrmse={p_metrics['composite_nrmse']:.4f} "
            f"greenspan_nrmse={g_metrics['composite_nrmse']:.4f} "
            f"r21={p_r[-1]:.1f} max_m={float(jnp.max(obs_c.max_cell_mass)):.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
