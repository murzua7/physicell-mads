"""Phase 2 One-Shot Locked Freeze Evaluator for physicell-mads (Exp F1, F2, F3).

Enforces strict Recursive Model Improvement (RMI) custody:
- Refuses to open ``locked_wm983b_10k`` or ``locked_wm793b`` unless ``--execute-one-shot-freeze``
  is explicitly passed on a clean git tree matching the immutable annotated freeze tag.
- Refuses to overwrite an existing freeze output JSON (strict single-shot guarantee).
- Evaluates 7 frozen models (zero refit!) on Building, ``locked_wm983b_10k`` (n=146), and
  ``locked_wm793b`` (n=538) with paired spheroid-level bootstrap 90% CIs (Exp F1), black-box
  10-seed Neural ODE & GRU-RNN rivals (Exp F2), and Job 9410135 Bayesian 95% predictive intervals
  + Building-calibrated Split-Conformal 90%/95% bands (Exp F3).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from physicell_mads.ablations.confinement import (
    _day_step_indices,
    apply_poststep_corrector,
    score_unconstrained_spheroid_rmse,
    simulate_spheroid_neural_tier3,
)
from physicell_mads.ablations.speed_and_baselines import (
    query_hw_memory,
    simulate_gru_trajectory,
    simulate_neural_ode_trajectory,
)
from physicell_mads.browning_data import (
    DEFAULT_BROWNING_CSV,
    DaySummary,
    SpheroidRecord,
    file_sha256,
    load_rmi_split,
    summarize_by_day,
)
from physicell_mads.greenspan_baseline import GreenspanParams, simulate_greenspan_trajectory
from physicell_mads.spheroid_2d import (
    Spheroid2DConfig,
    Spheroid2DParams,
    default_spheroid_params,
    simulate_spheroid_2d,
    unpack_unconstrained,
)

jax.config.update("jax_enable_x64", True)


def _git_clean_and_tag_check(repo_dir: Path, expected_tag: str) -> dict[str, Any]:
    status = subprocess.check_output(["git", "-C", str(repo_dir), "status", "--porcelain"], text=True).strip()
    head_sha = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()
    tag_sha = subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-list", "-n", "1", expected_tag], text=True
    ).strip()
    if status:
        raise RuntimeError(f"Refusing locked freeze on dirty git tree:\n{status}")
    if head_sha != tag_sha:
        raise RuntimeError(f"HEAD ({head_sha}) does not match freeze tag {expected_tag} ({tag_sha})")
    return {"git_dirty": False, "git_head_sha": head_sha, "freeze_tag": expected_tag, "tag_sha": tag_sha}


def _to_jax_weights(raw: dict[str, Any]) -> dict[str, jax.Array]:
    return {k: jnp.asarray(v, dtype=jnp.float64) for k, v in raw.items()}


def _group_by_cohort(records: tuple[SpheroidRecord, ...]) -> dict[tuple[str, int], tuple[SpheroidRecord, ...]]:
    buckets: dict[tuple[str, int], list[SpheroidRecord]] = {}
    for rec in records:
        buckets.setdefault((rec.cell_line, rec.initial_cells_3d), []).append(rec)
    return {k: tuple(buckets[k]) for k in sorted(buckets)}


def _paired_bootstrap_cis(
    preds_by_model: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    records_by_summary: list[list[SpheroidRecord]],
    *,
    anchor_model: str = "physicell_mads_frozen",
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Spheroid-level stratified paired bootstrap 90% CIs across all day cohorts."""
    rng = np.random.default_rng(seed)
    n_days = len(records_by_summary)
    obs_arrays = [
        (
            np.array([r.r_um for r in grp], dtype=np.float64),
            np.array([r.phi for r in grp], dtype=np.float64),
            np.array([r.eta for r in grp], dtype=np.float64),
        )
        for grp in records_by_summary
    ]

    boot_r = np.empty((n_boot, n_days), dtype=np.float64)
    boot_p = np.empty((n_boot, n_days), dtype=np.float64)
    boot_e = np.empty((n_boot, n_days), dtype=np.float64)
    for d in range(n_days):
        rs, ps, es = obs_arrays[d]
        m = len(rs)
        idx = rng.integers(0, m, size=(n_boot, m))
        boot_r[:, d] = np.mean(rs[idx], axis=1)
        boot_p[:, d] = np.mean(ps[idx], axis=1)
        boot_e[:, d] = np.mean(es[idx], axis=1)

    nrmse_boot: dict[str, np.ndarray] = {}
    for name, (pr, pp, pe) in preds_by_model.items():
        rmse_r = np.sqrt(np.mean((pr[None, :] - boot_r) ** 2, axis=1))
        rmse_p = np.sqrt(np.mean((pp[None, :] - boot_p) ** 2, axis=1))
        rmse_e = np.sqrt(np.mean((pe[None, :] - boot_e) ** 2, axis=1))
        nrmse_boot[name] = np.sqrt(((rmse_r / 350.0) ** 2 + rmse_p**2 + rmse_e**2) / 3.0)

    anchor = nrmse_boot[anchor_model]
    out: dict[str, Any] = {"n_boot": n_boot, "anchor_model": anchor_model, "models": {}}
    for name, arr in nrmse_boot.items():
        diff = arr - anchor  # positive => anchor (physicell_mads) beats rival!
        out["models"][name] = {
            "nrmse_ci90": [round(float(np.percentile(arr, 5.0)), 6), round(float(np.percentile(arr, 95.0)), 6)],
            "paired_diff_vs_anchor_ci90": [
                round(float(np.percentile(diff, 5.0)), 6),
                round(float(np.percentile(diff, 95.0)), 6),
            ],
            "prob_anchor_beats_rival": round(float(np.mean(anchor < arr)), 4),
        }
    return out


def _conformal_quantile(abs_res: np.ndarray, alpha: float) -> float:
    n = len(abs_res)
    if n == 0:
        return 0.0
    level = min(float(np.ceil((n + 1) * (1.0 - alpha)) / n), 1.0)
    return float(np.quantile(abs_res, level, method="higher"))


def _eval_cohort_all_models(
    cfg: Spheroid2DConfig,
    records: tuple[SpheroidRecord, ...],
    *,
    p_map: Spheroid2DParams,
    greenspan_p: GreenspanParams,
    ode_weights: list[dict[str, jax.Array]],
    gru_weights: list[dict[str, jax.Array]],
    c1_theta: jax.Array,
    c1_weights: dict[str, jax.Array],
    c3_theta: jax.Array,
    c3_weights: dict[str, jax.Array],
    hmc_thetas: np.ndarray,
    conformal_q: dict[str, dict[str, float]] | None = None,
    building_rep_sd: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate all 7 frozen models + Bayesian HMC predictive draws + conformal coverage on one cohort."""
    summaries = summarize_by_day(records)
    days = np.array([float(s.day) for s in summaries], dtype=np.float64)
    t_init = float(days[0])
    t_rel = jnp.asarray(days - t_init, dtype=jnp.float64)
    total_days = float(days[-1] - t_init)
    step_idx = _day_step_indices(days, t_init, cfg.dt_macro_min)
    r0 = float(summaries[0].mean_r_um)
    p0 = float(summaries[0].mean_phi)
    e0 = float(summaries[0].mean_eta)

    def _sim_phys(p: Spheroid2DParams):
        _, ob = simulate_spheroid_2d(
            p, cfg, r_init_um=r0, total_days=total_days, init_phi=p0, init_eta=e0, use_remat=False
        )
        return ob

    sim_phys_jit = jax.jit(_sim_phys)

    # 1. Uncalibrated PhysiCell defaults
    ob_def = sim_phys_jit(default_spheroid_params())
    pred_def = (
        np.asarray(ob_def.r_area_um[step_idx], dtype=np.float64),
        np.asarray(ob_def.phi[step_idx], dtype=np.float64),
        np.asarray(ob_def.eta[step_idx], dtype=np.float64),
    )

    # 2. Frozen physicell-mads MAP
    ob_mads = sim_phys_jit(p_map)
    pred_mads = (
        np.asarray(ob_mads.r_area_um[step_idx], dtype=np.float64),
        np.asarray(ob_mads.phi[step_idx], dtype=np.float64),
        np.asarray(ob_mads.eta[step_idx], dtype=np.float64),
    )

    # 3. Greenspan (1972) ODE
    pred_green = simulate_greenspan_trajectory(greenspan_p, r0, t_init, days)

    # 4. 10-seed Black-Box Neural ODE
    ode_sim = jax.jit(lambda w: simulate_neural_ode_trajectory(w, r0, p0, e0, t_init, days))
    ode_rs, ode_ps, ode_es = [], [], []
    for w in ode_weights:
        rr, pp, ee = ode_sim(w)
        ode_rs.append(np.asarray(rr, dtype=np.float64))
        ode_ps.append(np.asarray(pp, dtype=np.float64))
        ode_es.append(np.asarray(ee, dtype=np.float64))
    pred_ode = (np.mean(ode_rs, axis=0), np.mean(ode_ps, axis=0), np.mean(ode_es, axis=0))

    # 5. 10-seed Black-Box GRU-RNN
    gru_sim = jax.jit(lambda w: simulate_gru_trajectory(w, r0, p0, e0, t_init, days))
    gru_rs, gru_ps, gru_es = [], [], []
    for w in gru_weights:
        rr, pp, ee = gru_sim(w)
        gru_rs.append(np.asarray(rr, dtype=np.float64))
        gru_ps.append(np.asarray(pp, dtype=np.float64))
        gru_es.append(np.asarray(ee, dtype=np.float64))
    pred_gru = (np.mean(gru_rs, axis=0), np.mean(gru_ps, axis=0), np.mean(gru_es, axis=0))

    # 6. Unconfined Post-Step Corrector (Exp C1)
    ob_c1 = sim_phys_jit(unpack_unconstrained(c1_theta))
    r_c1, p_c1, e_c1 = apply_poststep_corrector(
        c1_weights, t_rel, ob_c1.r_area_um[step_idx], ob_c1.phi[step_idx], ob_c1.eta[step_idx]
    )
    pred_c1 = (
        np.asarray(r_c1, dtype=np.float64),
        np.asarray(p_c1, dtype=np.float64),
        np.asarray(e_c1, dtype=np.float64),
    )
    r_c1_phys = np.asarray(ob_c1.r_area_um[step_idx], dtype=np.float64)
    c1_mass_gap = float(np.max(np.abs(pred_c1[0] ** 2 - r_c1_phys**2) / np.maximum(r_c1_phys**2, 1.0)))

    # 7. Neural Tier-3 MADS (Exp C3)
    _, ob_c3 = jax.jit(
        lambda: simulate_spheroid_neural_tier3(
            unpack_unconstrained(c3_theta), c3_weights, cfg, r0, total_days, init_phi=p0, init_eta=e0, use_remat=False
        )
    )()
    pred_c3 = (
        np.asarray(ob_c3.r_area_um[step_idx], dtype=np.float64),
        np.asarray(ob_c3.phi[step_idx], dtype=np.float64),
        np.asarray(ob_c3.eta[step_idx], dtype=np.float64),
    )

    # 8. Bayesian HMC 256-draw posterior predictive trajectories (batched in chunks of 32 for low VRAM)
    step_idx_j = jnp.asarray(step_idx, dtype=jnp.int32)

    def _sim_draw(th: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        _, ob = simulate_spheroid_2d(
            unpack_unconstrained(th),
            cfg,
            r_init_um=r0,
            total_days=total_days,
            init_phi=p0,
            init_eta=e0,
            use_remat=False,
        )
        return ob.r_area_um[step_idx_j], ob.phi[step_idx_j], ob.eta[step_idx_j]

    vmap_draw = jax.jit(jax.vmap(_sim_draw))
    dr_list, dp_list, de_list = [], [], []
    chunk = 32
    for start in range(0, len(hmc_thetas), chunk):
        th_c = jnp.asarray(hmc_thetas[start : start + chunk], dtype=jnp.float64)
        rr, pp, ee = vmap_draw(th_c)
        dr_list.append(np.asarray(rr, dtype=np.float64))
        dp_list.append(np.asarray(pp, dtype=np.float64))
        de_list.append(np.asarray(ee, dtype=np.float64))
    hmc_r = np.concatenate(dr_list, axis=0)
    hmc_p = np.concatenate(dp_list, axis=0)
    hmc_e = np.concatenate(de_list, axis=0)

    # Posterior predictive 95% bands (adding day-mean SE & individual biological SD cleanly!)
    obs_r = np.array([s.mean_r_um for s in summaries], dtype=np.float64)
    obs_p = np.array([s.mean_phi for s in summaries], dtype=np.float64)
    obs_e = np.array([s.mean_eta for s in summaries], dtype=np.float64)
    se_r = np.array([s.std_r_um / np.sqrt(max(s.n, 1)) for s in summaries], dtype=np.float64)
    se_p = np.array([s.std_phi / np.sqrt(max(s.n, 1)) for s in summaries], dtype=np.float64)
    se_e = np.array([s.std_eta / np.sqrt(max(s.n, 1)) for s in summaries], dtype=np.float64)

    # Replicate-level residuals & coverage
    rng_uq = np.random.default_rng(9410135)
    n_draws = hmc_r.shape[0]
    day_to_idx = {int(s.day): i for i, s in enumerate(summaries)}
    rep_sd_r = (
        float(building_rep_sd["r_um"])
        if building_rep_sd
        else float(np.median([s.std_r_um for s in summaries if s.n > 1]))
    )
    rep_sd_p = (
        float(building_rep_sd["phi"])
        if building_rep_sd
        else float(np.median([s.std_phi for s in summaries if s.n > 1]))
    )
    rep_sd_e = (
        float(building_rep_sd["eta"])
        if building_rep_sd
        else float(np.median([s.std_eta for s in summaries if s.n > 1]))
    )

    # Predictive draws for day means (param uncertainty + observational SE)
    mean_pred_r = hmc_r + rng_uq.normal(0.0, 1.0, size=hmc_r.shape) * se_r[None, :]
    mean_pred_p = np.clip(hmc_p + rng_uq.normal(0.0, 1.0, size=hmc_p.shape) * se_p[None, :], 0.0, 1.0)
    mean_pred_e = np.clip(hmc_e + rng_uq.normal(0.0, 1.0, size=hmc_e.shape) * se_e[None, :], 0.0, 1.0)
    mean_cov_r = int(
        np.sum((obs_r >= np.percentile(mean_pred_r, 2.5, axis=0)) & (obs_r <= np.percentile(mean_pred_r, 97.5, axis=0)))
    )
    mean_cov_p = int(
        np.sum((obs_p >= np.percentile(mean_pred_p, 2.5, axis=0)) & (obs_p <= np.percentile(mean_pred_p, 97.5, axis=0)))
    )
    mean_cov_e = int(
        np.sum((obs_e >= np.percentile(mean_pred_e, 2.5, axis=0)) & (obs_e <= np.percentile(mean_pred_e, 97.5, axis=0)))
    )

    # Predictive draws for individual spheroids (param uncertainty + Building biological replicate SD)
    ind_pred_r = hmc_r + rng_uq.normal(0.0, rep_sd_r, size=(n_draws, len(summaries)))
    ind_pred_p = np.clip(hmc_p + rng_uq.normal(0.0, rep_sd_p, size=(n_draws, len(summaries))), 0.0, 1.0)
    ind_pred_e = np.clip(hmc_e + rng_uq.normal(0.0, rep_sd_e, size=(n_draws, len(summaries))), 0.0, 1.0)
    b_lo_r, b_hi_r = np.percentile(ind_pred_r, 2.5, axis=0), np.percentile(ind_pred_r, 97.5, axis=0)
    b_lo_p, b_hi_p = np.percentile(ind_pred_p, 2.5, axis=0), np.percentile(ind_pred_p, 97.5, axis=0)
    b_lo_e, b_hi_e = np.percentile(ind_pred_e, 2.5, axis=0), np.percentile(ind_pred_e, 97.5, axis=0)

    bay_rep_hits = {"r": 0, "phi": 0, "eta": 0}
    conf90_hits = {"r": 0, "phi": 0, "eta": 0}
    conf95_hits = {"r": 0, "phi": 0, "eta": 0}
    raw_abs_res = {"r": [], "phi": [], "eta": []}
    for rec in records:
        di = day_to_idx[rec.day]
        raw_abs_res["r"].append(abs(rec.r_um - pred_mads[0][di]))
        raw_abs_res["phi"].append(abs(rec.phi - pred_mads[1][di]))
        raw_abs_res["eta"].append(abs(rec.eta - pred_mads[2][di]))
        bay_rep_hits["r"] += int(b_lo_r[di] <= rec.r_um <= b_hi_r[di])
        bay_rep_hits["phi"] += int(b_lo_p[di] <= rec.phi <= b_hi_p[di])
        bay_rep_hits["eta"] += int(b_lo_e[di] <= rec.eta <= b_hi_e[di])
        if conformal_q is not None:
            conf90_hits["r"] += int(abs(rec.r_um - pred_mads[0][di]) <= conformal_q["q90"]["r_um"])
            conf90_hits["phi"] += int(abs(rec.phi - pred_mads[1][di]) <= conformal_q["q90"]["phi"])
            conf90_hits["eta"] += int(abs(rec.eta - pred_mads[2][di]) <= conformal_q["q90"]["eta"])
            conf95_hits["r"] += int(abs(rec.r_um - pred_mads[0][di]) <= conformal_q["q95"]["r_um"])
            conf95_hits["phi"] += int(abs(rec.phi - pred_mads[1][di]) <= conformal_q["q95"]["phi"])
            conf95_hits["eta"] += int(abs(rec.eta - pred_mads[2][di]) <= conformal_q["q95"]["eta"])

    preds_map = {
        "uncalibrated_physicell_default": pred_def,
        "physicell_mads_frozen": pred_mads,
        "greenspan_1972": pred_green,
        "blackbox_neural_ode_10seed": pred_ode,
        "blackbox_gru_rnn_10seed": pred_gru,
        "unconfined_corrector_c1": pred_c1,
        "neural_tier3_mads_c3": pred_c3,
    }
    models_out = {}
    for mname, (pr, pp, pe) in preds_map.items():
        models_out[mname] = score_unconstrained_spheroid_rmse(pr, pp, pe, summaries)
    models_out["physicell_mads_frozen"]["max_rel_lineage_residual"] = float(jnp.max(ob_mads.rel_lineage_residual))
    models_out["physicell_mads_frozen"]["max_o2_ledger_residual"] = float(jnp.max(ob_mads.o2_ledger_residual))
    models_out["physicell_mads_frozen"]["max_cell_mass"] = float(jnp.max(ob_mads.max_cell_mass))
    models_out["unconfined_corrector_c1"]["max_implied_tier0_biomass_gap"] = c1_mass_gap
    models_out["neural_tier3_mads_c3"]["max_rel_lineage_residual"] = float(jnp.max(ob_c3.rel_lineage_residual))
    models_out["neural_tier3_mads_c3"]["max_o2_ledger_residual"] = float(jnp.max(ob_c3.o2_ledger_residual))

    # Group records matching each DaySummary for paired bootstrap
    recs_by_day = [[r for r in records if r.day == s.day] for s in summaries]
    boot = _paired_bootstrap_cis(preds_map, recs_by_day, anchor_model="physicell_mads_frozen")

    n_rec = len(records)
    n_day_tot = 3 * len(summaries)
    uq_out: dict[str, Any] = {
        "n_hmc_draws": int(n_draws),
        "bayesian_95_day_mean_coverage": {
            "covered": int(mean_cov_r + mean_cov_p + mean_cov_e),
            "total": int(n_day_tot),
            "pct": round(100.0 * (mean_cov_r + mean_cov_p + mean_cov_e) / max(n_day_tot, 1), 2),
            "by_observable": {
                "r": f"{mean_cov_r}/{len(summaries)}",
                "phi": f"{mean_cov_p}/{len(summaries)}",
                "eta": f"{mean_cov_e}/{len(summaries)}",
            },
        },
        "bayesian_95_individual_spheroid_coverage": {
            "covered": int(sum(bay_rep_hits.values())),
            "total": int(3 * n_rec),
            "pct": round(100.0 * sum(bay_rep_hits.values()) / max(3 * n_rec, 1), 2),
            "by_observable": {k: round(100.0 * v / max(n_rec, 1), 2) for k, v in bay_rep_hits.items()},
        },
    }
    if conformal_q is not None:
        uq_out["split_conformal_90_individual_coverage"] = {
            "covered": int(sum(conf90_hits.values())),
            "total": int(3 * n_rec),
            "pct": round(100.0 * sum(conf90_hits.values()) / max(3 * n_rec, 1), 2),
            "by_observable": {k: round(100.0 * v / max(n_rec, 1), 2) for k, v in conf90_hits.items()},
        }
        uq_out["split_conformal_95_individual_coverage"] = {
            "covered": int(sum(conf95_hits.values())),
            "total": int(3 * n_rec),
            "pct": round(100.0 * sum(conf95_hits.values()) / max(3 * n_rec, 1), 2),
            "by_observable": {k: round(100.0 * v / max(n_rec, 1), 2) for k, v in conf95_hits.items()},
        }

    return {
        "n_spheroids": n_rec,
        "days": days.tolist(),
        "models": models_out,
        "paired_bootstrap_90ci": boot,
        "uncertainty_exp_f3": uq_out,
        "_internal_preds": preds_map,
        "_internal_summaries": summaries,
        "_internal_recs_by_day": recs_by_day,
        "_internal_abs_res": raw_abs_res,
    }


def _strip_internal(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_internal")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 One-Shot Locked Freeze Evaluator (Exp F1, F2, F3).")
    parser.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--csv", type=Path, default=DEFAULT_BROWNING_CSV)
    parser.add_argument("--building-json", type=Path, required=True)
    parser.add_argument("--hmc-json", type=Path, required=True)
    parser.add_argument("--c1-json", type=Path, required=True)
    parser.add_argument("--c3-json", type=Path, required=True)
    parser.add_argument("--f2-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--freeze-tag", type=str, default="v1.0.0")
    parser.add_argument("--execute-one-shot-freeze", action="store_true")
    parser.add_argument("--dry-run-building-only", action="store_true")
    parser.add_argument("--slurm-job-id", type=str, default="local")
    args = parser.parse_args()

    if not args.execute_one_shot_freeze and not args.dry_run_building_only:
        raise SystemExit("Pass either --dry-run-building-only or --execute-one-shot-freeze.")
    if args.execute_one_shot_freeze and args.out.exists():
        raise RuntimeError(f"Refusing second freeze run: output already exists at {args.out}")

    git_info: dict[str, Any] = {"dry_run": True}
    if args.execute_one_shot_freeze:
        git_info = _git_clean_and_tag_check(args.repo_dir, args.freeze_tag)

    t0 = time.perf_counter()
    csv_sha = file_sha256(args.csv)

    # Load ALL 7 frozen artifacts (strictly Building-trained; zero refitting!)
    b_data = json.loads(args.building_json.read_text(encoding="utf-8"))
    pm = b_data["physicell_mads_params"]
    p_map = Spheroid2DParams(
        prolif_rate_per_min=jnp.asarray(pm["prolif_rate_per_min"], dtype=jnp.float64),
        o2_uptake_live_per_min=jnp.asarray(pm["o2_uptake_live_per_min"], dtype=jnp.float64),
        o2_arrest_gap_mmhg=jnp.asarray(
            pm["o2_prolif_threshold_mmhg"] - pm["o2_necrosis_threshold_mmhg"], dtype=jnp.float64
        ),
        necrosis_rate_per_min=jnp.asarray(pm["necrosis_rate_per_min"], dtype=jnp.float64),
        necrosis_clearance_per_min=jnp.asarray(pm["necrosis_clearance_per_min"], dtype=jnp.float64),
    )
    gp_raw = b_data["building_wm983b_ic5000"]["greenspan_1972_rival"]["params"]
    greenspan_p = GreenspanParams(
        s_per_day=float(gp_raw["s_per_day"]),
        q_ratio=float(gp_raw["q_ratio"]),
        r_c_um=float(gp_raw["r_c_um"]),
        gamma=float(gp_raw["gamma"]),
    )

    hmc_data = json.loads(args.hmc_json.read_text(encoding="utf-8"))
    hmc_thetas = np.asarray(hmc_data["posterior_theta_draws_sample"], dtype=np.float64)

    c1_data = json.loads(args.c1_json.read_text(encoding="utf-8"))
    c1_art = c1_data["frozen_unconfined_corrector_artifact"]
    c1_theta = jnp.asarray(c1_art["theta"], dtype=jnp.float64)
    c1_weights = _to_jax_weights(c1_art["weights"])

    c3_data = json.loads(args.c3_json.read_text(encoding="utf-8"))
    c3_art = c3_data["frozen_neural_tier3_artifact"]
    c3_theta = jnp.asarray(c3_art["theta"], dtype=jnp.float64)
    c3_weights = _to_jax_weights(c3_art["weights"])

    f2_data = json.loads(args.f2_json.read_text(encoding="utf-8"))
    ode_weights = [_to_jax_weights(w) for w in f2_data["frozen_weights"]["neural_ode_10seed"]]
    gru_weights = [_to_jax_weights(w) for w in f2_data["frozen_weights"]["gru_rnn_10seed"]]

    cfg = Spheroid2DConfig()
    # 1. Calibrate Split-Conformal quantiles & biological replicate SD strictly on Building (IC=5000)!
    b_recs = load_rmi_split("building", path=args.csv)
    b_sums = summarize_by_day(b_recs)
    building_rep_sd = {
        "r_um": float(np.sqrt(np.mean([s.std_r_um**2 for s in b_sums if s.n > 1]))),
        "phi": float(np.sqrt(np.mean([s.std_phi**2 for s in b_sums if s.n > 1]))),
        "eta": float(np.sqrt(np.mean([s.std_eta**2 for s in b_sums if s.n > 1]))),
    }
    b_eval_raw = _eval_cohort_all_models(
        cfg,
        b_recs,
        p_map=p_map,
        greenspan_p=greenspan_p,
        ode_weights=ode_weights,
        gru_weights=gru_weights,
        c1_theta=c1_theta,
        c1_weights=c1_weights,
        c3_theta=c3_theta,
        c3_weights=c3_weights,
        hmc_thetas=hmc_thetas,
        conformal_q=None,
        building_rep_sd=building_rep_sd,
    )
    abs_res_b = b_eval_raw["_internal_abs_res"]
    conformal_q = {
        "q90": {
            "r_um": _conformal_quantile(np.asarray(abs_res_b["r"]), alpha=0.10),
            "phi": _conformal_quantile(np.asarray(abs_res_b["phi"]), alpha=0.10),
            "eta": _conformal_quantile(np.asarray(abs_res_b["eta"]), alpha=0.10),
        },
        "q95": {
            "r_um": _conformal_quantile(np.asarray(abs_res_b["r"]), alpha=0.05),
            "phi": _conformal_quantile(np.asarray(abs_res_b["phi"]), alpha=0.05),
            "eta": _conformal_quantile(np.asarray(abs_res_b["eta"]), alpha=0.05),
        },
        "calibration_split": "building_wm983b_ic5000",
        "n_calibration_spheroids": len(b_recs),
    }
    # Re-attach conformal coverage on Building for completeness
    b_eval = _eval_cohort_all_models(
        cfg,
        b_recs,
        p_map=p_map,
        greenspan_p=greenspan_p,
        ode_weights=ode_weights,
        gru_weights=gru_weights,
        c1_theta=c1_theta,
        c1_weights=c1_weights,
        c3_theta=c3_theta,
        c3_weights=c3_weights,
        hmc_thetas=hmc_thetas,
        conformal_q=conformal_q,
        building_rep_sd=building_rep_sd,
    )

    rep: dict[str, Any] = {
        "protocol": "Phase 2 One-Shot Locked Freeze (Exp F1 CIs + Exp F2 Black-Box Rivals + Exp F3 UQ)",
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_csv": str(args.csv),
        "dataset_sha256": csv_sha,
        "git_custody": git_info,
        "locked_splits_opened": bool(args.execute_one_shot_freeze),
        "building_conformal_quantiles": conformal_q,
        "building_replicate_sd": building_rep_sd,
        "building_wm983b_ic5000": _strip_internal(b_eval),
    }

    if args.execute_one_shot_freeze:
        # 2. Locked Split 1: WM983b IC=10000 (n=146, zero-refit 2x upward seeding intervention)
        recs_10k = load_rmi_split("locked_wm983b_10k", path=args.csv, allow_locked_freeze=True)
        eval_10k = _eval_cohort_all_models(
            cfg,
            recs_10k,
            p_map=p_map,
            greenspan_p=greenspan_p,
            ode_weights=ode_weights,
            gru_weights=gru_weights,
            c1_theta=c1_theta,
            c1_weights=c1_weights,
            c3_theta=c3_theta,
            c3_weights=c3_weights,
            hmc_thetas=hmc_thetas,
            conformal_q=conformal_q,
            building_rep_sd=building_rep_sd,
        )
        rep["locked_wm983b_10k"] = _strip_internal(eval_10k)

        # 3. Locked Split 2: WM793b (n=538 across all seeding cohorts, zero-refit brand-new melanoma cell line!)
        recs_793 = load_rmi_split("locked_wm793b", path=args.csv, allow_locked_freeze=True)
        cohorts_793 = _group_by_cohort(recs_793)
        per_cohort_793: dict[str, Any] = {}
        pooled_preds: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        pooled_summaries: list[DaySummary] = []
        pooled_recs_by_day: list[list[SpheroidRecord]] = []
        pooled_bay_mean_cov = [0, 0]
        pooled_bay_ind_cov = [0, 0]
        pooled_c90_cov = [0, 0]
        pooled_c95_cov = [0, 0]

        for (cl, ic), c_recs in cohorts_793.items():
            ckey = f"wm{cl}_ic{ic}"
            ev = _eval_cohort_all_models(
                cfg,
                c_recs,
                p_map=p_map,
                greenspan_p=greenspan_p,
                ode_weights=ode_weights,
                gru_weights=gru_weights,
                c1_theta=c1_theta,
                c1_weights=c1_weights,
                c3_theta=c3_theta,
                c3_weights=c3_weights,
                hmc_thetas=hmc_thetas,
                conformal_q=conformal_q,
                building_rep_sd=building_rep_sd,
            )
            per_cohort_793[ckey] = _strip_internal(ev)
            pooled_summaries.extend(ev["_internal_summaries"])
            pooled_recs_by_day.extend(ev["_internal_recs_by_day"])
            for mname, triple in ev["_internal_preds"].items():
                pooled_preds.setdefault(mname, []).append(triple)
            uq = ev["uncertainty_exp_f3"]
            pooled_bay_mean_cov[0] += uq["bayesian_95_day_mean_coverage"]["covered"]
            pooled_bay_mean_cov[1] += uq["bayesian_95_day_mean_coverage"]["total"]
            pooled_bay_ind_cov[0] += uq["bayesian_95_individual_spheroid_coverage"]["covered"]
            pooled_bay_ind_cov[1] += uq["bayesian_95_individual_spheroid_coverage"]["total"]
            pooled_c90_cov[0] += uq["split_conformal_90_individual_coverage"]["covered"]
            pooled_c90_cov[1] += uq["split_conformal_90_individual_coverage"]["total"]
            pooled_c95_cov[0] += uq["split_conformal_95_individual_coverage"]["covered"]
            pooled_c95_cov[1] += uq["split_conformal_95_individual_coverage"]["total"]

        pooled_preds_cat = {
            mname: (
                np.concatenate([t[0] for t in triples]),
                np.concatenate([t[1] for t in triples]),
                np.concatenate([t[2] for t in triples]),
            )
            for mname, triples in pooled_preds.items()
        }
        pooled_models = {
            mname: score_unconstrained_spheroid_rmse(pr, pp, pe, tuple(pooled_summaries))
            for mname, (pr, pp, pe) in pooled_preds_cat.items()
        }
        pooled_boot = _paired_bootstrap_cis(pooled_preds_cat, pooled_recs_by_day, anchor_model="physicell_mads_frozen")
        rep["locked_wm793b"] = {
            "n_spheroids": len(recs_793),
            "cohorts": list(per_cohort_793.keys()),
            "pooled_models": pooled_models,
            "pooled_paired_bootstrap_90ci": pooled_boot,
            "pooled_uncertainty_exp_f3": {
                "bayesian_95_day_mean_coverage": {
                    "covered": pooled_bay_mean_cov[0],
                    "total": pooled_bay_mean_cov[1],
                    "pct": round(100.0 * pooled_bay_mean_cov[0] / max(pooled_bay_mean_cov[1], 1), 2),
                },
                "bayesian_95_individual_spheroid_coverage": {
                    "covered": pooled_bay_ind_cov[0],
                    "total": pooled_bay_ind_cov[1],
                    "pct": round(100.0 * pooled_bay_ind_cov[0] / max(pooled_bay_ind_cov[1], 1), 2),
                },
                "split_conformal_90_individual_coverage": {
                    "covered": pooled_c90_cov[0],
                    "total": pooled_c90_cov[1],
                    "pct": round(100.0 * pooled_c90_cov[0] / max(pooled_c90_cov[1], 1), 2),
                },
                "split_conformal_95_individual_coverage": {
                    "covered": pooled_c95_cov[0],
                    "total": pooled_c95_cov[1],
                    "pct": round(100.0 * pooled_c95_cov[0] / max(pooled_c95_cov[1], 1), 2),
                },
            },
            "per_cohort": per_cohort_793,
        }

    rep["elapsed_s"] = round(time.perf_counter() - t0, 2)
    rep["hardware"] = query_hw_memory()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(rep, indent=2)
    args.out.write_text(payload, encoding="utf-8")
    out_sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print(f"LOCKED_FREEZE_DONE opened={rep['locked_splits_opened']} out={args.out} sha256={out_sha}", flush=True)


if __name__ == "__main__":
    main()
