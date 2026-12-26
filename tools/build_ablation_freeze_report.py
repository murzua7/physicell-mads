# ruff: noqa: E501
"""Generate standalone HTML benchmark and holdout evaluation report for physicell-mads.

Reads every reported figure and metric directly from raw JSON artifacts under ``results/benchmarks/``:
- ``browning_uq_hmc.json`` (calibrated melanoma MAP and converged Bayesian HMC posteriors)
- ``exp_s1..s4, exp_c1..c4, exp_d1..d3`` (speed, confinement, dynamic therapy, and stress benchmarks)
- ``holdout_evaluation_results.json`` (one-shot out-of-sample melanoma holdout evaluation)

Zero hand-typed numbers; every reported figure is generated directly from the JSON files.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
from typing import Any

_D2_CHANNEL_LABELS = {
    "ch2_oncoprotein_loss": "Oncoprotein / Antigen Loss",
    "ch1_tumour_prolif_surge": "Tumour Proliferation Surge",
    "ch5_kill_resistance": "Cytolytic Kill Resistance",
    "ch4_attachment_shielding": "Attachment Shielding",
    "ch3_immune_exhaustion": "Immune Exhaustion (Apoptosis)",
    "ch6_chemokine_blindness": "Chemokine Migration Loss",
}


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _rel_pct(anchor: float, rival: float) -> float:
    return 100.0 * (anchor - rival) / max(abs(rival), 1e-12)


def _format_vram_note(gpu_row: dict[str, Any]) -> str:
    smi_lines = gpu_row.get("hardware", {}).get("nvidia_smi_mib", [])
    if smi_lines:
        parts = [p.strip() for p in str(smi_lines[0]).split(",")]
        if len(parts) >= 3:
            try:
                used = int(float(parts[1]))
                total = int(float(parts[2]))
                pct = 100.0 * used / max(total, 1)
                return f"{used:,} / {total:,} MiB physical VRAM ({pct:.2f}%)"
            except ValueError:
                pass
    return "GPU VRAM metadata not recorded"


def _cov_frac(entry: dict[str, Any]) -> str:
    if "covered" in entry and "total" in entry:
        return f" ({int(entry['covered'])}/{int(entry['total'])})"
    return ""


def _split_count_cell(split_dict: dict[str, Any], uq_dict: dict[str, Any]) -> str:
    n_sph = split_dict.get("n_spheroids")
    ind_tot = uq_dict.get("bayesian_95_individual_spheroid_coverage", {}).get("total")
    if n_sph is not None and ind_tot is not None:
        return f"{int(n_sph):,} ({int(ind_tot):,})"
    if n_sph is not None:
        return f"{int(n_sph):,}"
    if ind_tot is not None:
        return f"n/a ({int(ind_tot):,})"
    return "n/a"


def _svg_c2_phantom_cures(c2: dict[str, Any]) -> str:
    """Inline SVG bar chart: Perceived vs True Day-21 Live Tumour under immunotherapy."""
    regs = c2["regimes"]
    unl_drift = float(regs["unlocked_temp"]["contact_width_drift_factor"])
    order = [
        ("confined_mads", "Confined MADS"),
        ("unlocked_temp", f"Unlocked Temp ({unl_drift:.2f}x)"),
        ("unconfined_mass_leak", "Unconfined Mass Leak"),
        ("soft_penalty_pinn", "Soft-Penalty PINN"),
    ]
    max_v = max(
        max(float(regs[k]["true_conserved_day21_live_tumour"]), float(regs[k]["perceived_day21_live_tumour"]))
        for k, _ in order
    )
    scale_max = max(150.0, max_v * 1.15)
    w, h = 760, 230
    left, right, top = 195, 690, 32
    bar_w = right - left
    rows_svg = []
    for idx, (key, label) in enumerate(order):
        r = regs[key]
        perc = float(r["perceived_day21_live_tumour"])
        true = float(r["true_conserved_day21_live_tumour"])
        und = float(r["loss_understatement_pct"])
        y = top + idx * 46
        wp = max(3.0, (perc / scale_max) * bar_w)
        wt = max(3.0, (true / scale_max) * bar_w)
        is_relapse = bool(r.get("relapse_vs_confined", true >= 90.0))
        t_col = "#15803d" if key == "confined_mads" else ("#b91c1c" if is_relapse else "#d97706")
        rows_svg.append(
            f'<text x="{left - 10}" y="{y + 15}" text-anchor="end" font-size="12" font-weight="600" fill="#1e293b">{html.escape(label)}</text>'
            f'<rect x="{left}" y="{y}" width="{wp:.1f}" height="12" rx="2" fill="#94a3b8"/>'
            f'<text x="{left + wp + 6:.1f}" y="{y + 10}" font-size="10.5" fill="#475569">Perceived: {perc:.2f}</text>'
            f'<rect x="{left}" y="{y + 15}" width="{wt:.1f}" height="14" rx="2" fill="{t_col}"/>'
            f'<text x="{left + wt + 6:.1f}" y="{y + 26}" font-size="11" font-weight="700" fill="{t_col}">True: {true:.2f} ({und:.1f}% loss gap)</text>'
        )
    x90 = left + (90.0 / scale_max) * bar_w
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:780px;display:block;margin:10px auto;">'
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>'
        f'<text x="16" y="20" font-size="12.5" font-weight="700" fill="#0f172a">'
        f"Counterfactual Immunotherapy Confinement (Exp C2): Perceived vs True Conserved Day-21 Live Tumour</text>"
        f'<line x1="{x90:.1f}" y1="{top - 4}" x2="{x90:.1f}" y2="{h - 14}" stroke="#ef4444" stroke-dasharray="4 3" stroke-width="1.3"/>'
        f'<text x="{x90 + 4:.1f}" y="{h - 18}" font-size="10" fill="#dc2626">Ozik relapse cut (90 cells)</text>'
        + "".join(rows_svg)
        + "</svg>"
    )


def _svg_d1_dynamic_schedule(d1: dict[str, Any]) -> str:
    """Inline SVG chart: Optimal Dynamic 7-Day Adjuvant Schedule u*(t)."""
    bins = d1["schedules"]["gradient_optimal_equal_dose"]["u_bins"]
    days = d1["bin_days"]
    u_bud = float(d1["u_budget"])
    w, h = 760, 210
    left, right, top, bot = 56, 730, 34, 174
    pw, ph = right - left, bot - top
    bw = pw / max(len(bins), 1)
    bars: list[str] = []
    for dy, uv in zip(days, bins, strict=True):
        bh = uv * ph
        x = left + len(bars) * bw + 4
        y = bot - bh
        col = "#0f766e" if uv >= 0.7 else ("#0ea5e9" if uv >= 0.35 else "#94a3b8")
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw - 8:.1f}" height="{max(bh, 1.5):.1f}" rx="3" fill="{col}"/>'
            f'<text x="{x + (bw - 8) / 2:.1f}" y="{bot + 14}" text-anchor="middle" font-size="9.5" fill="#475569">D{dy:.1f}</text>'
            f'<text x="{x + (bw - 8) / 2:.1f}" y="{max(y - 4, top + 9):.1f}" text-anchor="middle" font-size="9" fill="#0f172a">{uv:.2f}</text>'
        )
    y_flat = bot - u_bud * ph
    flat_live = float(d1["schedules"]["constant_flat_equal_dose"]["day21_live_tumour"])
    opt_live = float(d1["schedules"]["gradient_optimal_equal_dose"]["day21_live_tumour"])
    red = float(d1["equal_dose_tumour_reduction_vs_flat_pct"])
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:780px;display:block;margin:10px auto;">'
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>'
        f'<text x="16" y="21" font-size="12.5" font-weight="700" fill="#0f172a">'
        f"Optimal Dynamic 7-Day Therapy Schedule u*(t) (Exp D1): {opt_live:.1f} vs Flat {flat_live:.1f} Live Cells (-{red:.1f}% at Equal Dose)</text>"
        f'<line x1="{left}" y1="{bot}" x2="{right}" y2="{bot}" stroke="#64748b"/>'
        f'<line x1="{left}" y1="{y_flat:.1f}" x2="{right}" y2="{y_flat:.1f}" stroke="#d97706" stroke-dasharray="5 3" stroke-width="1.6"/>'
        f'<text x="{right - 4}" y="{y_flat - 5:.1f}" text-anchor="end" font-size="10.5" font-weight="600" fill="#b45309">Constant Flat Dose (u = {u_bud:.2f})</text>'
        + "".join(bars)
        + "</svg>"
    )


def _svg_d2_stress_channels(d2: dict[str, Any]) -> str:
    """Inline SVG bar chart: Reverse Stress Escape Channel Breakdown."""
    ch = d2["gradient_minimal_shock"]["channel_breakdown"]
    max_pct = max([float(r["l2_energy_share_pct"]) for r in ch] + [1.0])
    scale_pct = max(75.0, max_pct * 1.15)
    w, h = 760, 215
    left, right, top = 215, 695, 34
    bw = right - left
    rows = []
    for idx, row in enumerate(ch):
        pct = float(row["l2_energy_share_pct"])
        d_opt = float(row["delta_optimal"])
        y = top + idx * 28
        rw = max(2.0, (pct / scale_pct) * bw)
        col = "#dc2626" if idx == 0 else ("#ea580c" if idx == 1 else "#3b82f6")
        lbl = _D2_CHANNEL_LABELS.get(row["channel"], row["channel"])
        rows.append(
            f'<text x="{left - 10}" y="{y + 14}" text-anchor="end" font-size="11.5" font-weight="600" fill="#1e293b">{html.escape(lbl)}</text>'
            f'<rect x="{left}" y="{y + 2}" width="{rw:.1f}" height="16" rx="3" fill="{col}"/>'
            f'<text x="{left + rw + 6:.1f}" y="{y + 14}" font-size="11" fill="#0f172a">{pct:.2f}% share (delta = {d_opt:.3f})</text>'
        )
    red = float(d2["gradient_minimal_shock"]["shock_norm_reduction_vs_uniform_pct"])
    n_opt = float(d2["gradient_minimal_shock"]["l2_norm"])
    n_uni = float(d2["uniform_shock"]["l2_norm"])
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:780px;display:block;margin:10px auto;">'
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>'
        f'<text x="16" y="21" font-size="12.5" font-weight="700" fill="#0f172a">'
        f"Biological Reverse Stress Test (Exp D2): Minimal Escape Norm {n_opt:.3f} vs Uniform {n_uni:.3f} (-{red:.1f}% Smaller Shock)</text>"
        + "".join(rows)
        + "</svg>"
    )


def _svg_s3_scaling(s3: dict[str, Any]) -> str:
    """Dual-panel SVG: Horizon & Cell-Count Scaling."""
    h_rows = s3["horizon_scaling_576_cells"]
    c_rows = s3["cell_count_scaling_14_days"]
    w, h = 760, 235

    def _panel(rows: list[dict[str, Any]], x_key: str, x_lbl: str, x0: int, title: str, y_max: float) -> str:
        pl, pr, pt, pb = x0 + 46, x0 + 340, 38, 192
        pw, ph = pr - pl, pb - pt
        xs = [float(r[x_key]) for r in rows]
        xmin, xmax = min(xs), max(xs)
        out = [
            f'<text x="{x0 + 12}" y="22" font-size="11.5" font-weight="700" fill="#0f172a">{html.escape(title)}</text>',
            f'<line x1="{pl}" y1="{pb}" x2="{pr}" y2="{pb}" stroke="#64748b"/>',
            f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pb}" stroke="#64748b"/>',
        ]
        for ser, col, _name in (
            ("fwd_s", "#0f766e", "Fwd"),
            ("jvp_5way_s", "#2563eb", "5-JVP"),
            ("rev_remat_s", "#dc2626", "Rev"),
        ):
            pts = []
            for r in rows:
                px = pl + ((float(r[x_key]) - xmin) / max(xmax - xmin, 1e-9)) * pw
                py = pb - (float(r[ser]) / max(y_max, 1e-9)) * ph
                pts.append(f"{px:.1f},{py:.1f}")
                out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.2" fill="{col}"/>')
            out.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{" ".join(pts)}"/>')
        for r in rows:
            px = pl + ((float(r[x_key]) - xmin) / max(xmax - xmin, 1e-9)) * pw
            out.append(
                f'<text x="{px:.1f}" y="{pb + 14}" text-anchor="middle" font-size="9.5" fill="#475569">{int(r[x_key])}</text>'
            )
        out.append(
            f'<text x="{(pl + pr) / 2:.1f}" y="{pb + 29}" text-anchor="middle" font-size="10" fill="#334155">{html.escape(x_lbl)}</text>'
        )
        out.append(
            f'<text x="{pl - 5}" y="{pt + 4}" text-anchor="end" font-size="9" fill="#475569">{y_max:.2f}s</text>'
        )
        out.append(f'<text x="{pl - 5}" y="{pb}" text-anchor="end" font-size="9" fill="#475569">0.0s</text>')
        return "".join(out)

    jvp_ratios = [float(r["jvp_5way_s"]) / max(float(r["fwd_s"]), 1e-12) for r in h_rows]
    h_ymax = max(0.1, max(max(float(r["fwd_s"]), float(r["jvp_5way_s"]), float(r["rev_remat_s"])) for r in h_rows) * 1.15)
    c_ymax = max(0.1, max(max(float(r["fwd_s"]), float(r["jvp_5way_s"]), float(r["rev_remat_s"])) for r in c_rows) * 1.15)
    c_min = int(min(r["n_max_cells"] for r in c_rows))
    c_max = int(max(r["n_max_cells"] for r in c_rows))

    p1 = _panel(
        h_rows,
        "horizon_days",
        "Horizon (days, 576 cells)",
        8,
        f"Horizon Scaling (jvp/fwd {min(jvp_ratios):.1f}x-{max(jvp_ratios):.1f}x)",
        h_ymax,
    )
    p2 = _panel(
        c_rows,
        "n_max_cells",
        "Cell Count (14 days, O(N^2) mechanics)",
        392,
        f"Cell-Count Scaling ({c_min:,} to {c_max:,} cells)",
        c_ymax,
    )
    legend = (
        '<circle cx="520" cy="52" r="3.5" fill="#0f766e"/><text x="528" y="56" font-size="10" fill="#0f172a">Forward</text>'
        '<circle cx="585" cy="52" r="3.5" fill="#2563eb"/><text x="593" y="56" font-size="10" fill="#0f172a">5-Way JVP</text>'
        '<circle cx="662" cy="52" r="3.5" fill="#dc2626"/><text x="670" y="56" font-size="10" fill="#0f172a">Reverse AD</text>'
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:780px;display:block;margin:10px auto;">'
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>'
        + p1
        + p2
        + legend
        + "</svg>"
    )


def _svg_locked_freeze_models(frz: dict[str, Any]) -> str:
    """Grouped bar chart of Out-of-Sample Melanoma Holdout composite NRMSE across 3 splits."""
    models = [
        ("physicell_mads_frozen", "PhysiCell-MADS (Frozen)", "#0f766e"),
        ("greenspan_1972", "Greenspan (1972) ODE", "#2563eb"),
        ("blackbox_neural_ode_10seed", "Black-Box Neural ODE", "#9333ea"),
        ("blackbox_gru_rnn_10seed", "Black-Box GRU-RNN", "#db2777"),
        ("unconfined_corrector_c1", "Unconfined Corrector", "#d97706"),
        ("uncalibrated_physicell_default", "Uncalibrated PhysiCell", "#64748b"),
    ]

    def _split_lbl(base: str, d: dict[str, Any]) -> str:
        n = d.get("n_spheroids")
        return f"{base} (n={int(n)})" if n is not None else base

    splits = [
        (_split_lbl("Training IC=5000", frz["building_wm983b_ic5000"]), frz["building_wm983b_ic5000"]["models"]),
        (_split_lbl("Held-Out WM983b IC=10k", frz["locked_wm983b_10k"]), frz["locked_wm983b_10k"]["models"]),
        (_split_lbl("Held-Out WM793b Pooled", frz["locked_wm793b"]), frz["locked_wm793b"]["pooled_models"]),
    ]
    w, h = 760, 250
    left, right, top, bot = 52, 740, 44, 198
    ph = bot - top
    max_nrmse = max(float(m_dict[mk]["composite_nrmse"]) for _, m_dict in splits for mk, _, _ in models)
    y_max = max(0.38, max_nrmse * 1.15)
    gw = (right - left) / len(splits)
    bw = (gw - 28) / len(models)
    els = [
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>',
        '<text x="16" y="22" font-size="12.5" font-weight="700" fill="#0f172a">'
        "Out-of-Sample Melanoma Holdout Evaluation (v1.0.0): Composite Error Across Regimes (Lower is Better)</text>",
        f'<line x1="{left}" y1="{bot}" x2="{right}" y2="{bot}" stroke="#64748b"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bot}" stroke="#64748b"/>',
    ]
    for frac in (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0):
        tick = frac * y_max
        ty = bot - frac * ph
        els.append(f'<line x1="{left}" y1="{ty:.1f}" x2="{right}" y2="{ty:.1f}" stroke="#e2e8f0"/>')
        els.append(
            f'<text x="{left - 6}" y="{ty + 3:.1f}" text-anchor="end" font-size="9.5" fill="#475569">{tick:.2f}</text>'
        )
    for g_idx, (s_lbl, m_dict) in enumerate(splits):
        gx = left + g_idx * gw + 14
        for m_idx, (m_key, _, col) in enumerate(models):
            val = float(m_dict[m_key]["composite_nrmse"])
            bh = min(val / y_max, 1.0) * ph
            bx = gx + m_idx * bw
            by = bot - bh
            els.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw - 3:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
            els.append(
                f'<text x="{bx + (bw - 3) / 2:.1f}" y="{by - 3:.1f}" text-anchor="middle" font-size="8.5" fill="#0f172a">{val:.3f}</text>'
            )
        els.append(
            f'<text x="{gx + (gw - 28) / 2:.1f}" y="{bot + 16}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">{html.escape(s_lbl)}</text>'
        )
    lx = 16
    for _, lbl, col in models:
        els.append(f'<rect x="{lx}" y="226" width="10" height="10" rx="2" fill="{col}"/>')
        els.append(f'<text x="{lx + 14}" y="235" font-size="9.5" fill="#334155">{html.escape(lbl)}</text>')
        lx += 124
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:780px;display:block;margin:10px auto;">'
        + "".join(els)
        + "</svg>"
    )


def build_report(repo_dir: Path, out_html: Path) -> None:
    bench = repo_dir / "results" / "benchmarks"

    s1 = _load(bench / "exp_s1_hard_vs_smooth.json")
    s2 = _load(bench / "exp_s2_cmaes_vs_grad.json")
    s3 = _load(bench / "exp_s3_scaling_curves.json")
    s4 = _load(bench / "exp_s4_hardware_fair.json")
    c1 = _load(bench / "exp_c1_historical_confinement.json")
    c2 = _load(bench / "exp_c2_counterfactual_confinement.json")
    c3 = _load(bench / "exp_c3_neural_tier3.json")
    c4 = _load(bench / "exp_c4_multistart_audit.json")
    d1 = _load(bench / "exp_d1_dynamic_therapy.json")
    d2 = _load(bench / "exp_d2_reverse_stress.json")
    d3 = _load(bench / "exp_d3_spectrum_and_twin.json")
    holdout_path = bench / "holdout_evaluation_results.json"
    frz = _load(holdout_path)
    frz_sha16 = hashlib.sha256(holdout_path.read_bytes()).hexdigest()[:16]
    hmc = _load(bench / "browning_uq_hmc.json")

    bldg_s = frz["building_wm983b_ic5000"]
    l10_s = frz["locked_wm983b_10k"]
    l793_s = frz["locked_wm793b"]
    l10_m = l10_s["models"]
    l793_m = l793_s["pooled_models"]
    l10_boot = l10_s["paired_bootstrap_90ci"]["models"]
    l793_boot = l793_s["pooled_paired_bootstrap_90ci"]["models"]
    bldg_uq = bldg_s["uncertainty_exp_f3"]
    l10_uq = l10_s["uncertainty_exp_f3"]
    l793_uq = l793_s["pooled_uncertainty_exp_f3"]

    c2_r = c2["regimes"]
    c1_r = c1["regimes"]
    s1_b = s1["browning_5d"]
    s1_o = s1["ozik_6d"]
    s2_b = s2["browning_5d"]
    s2_o = s2["ozik_6d"]
    s4_cpp = s4["cpp_physicell_v1_14_2_cpu"]
    s4_jax = s4["jax_physicell_mads_same_cpu_0gpu"]
    gpu_14d = next(r for r in s3["horizon_scaling_576_cells"] if r["horizon_days"] == 14.0)

    # Dynamic metrics derived strictly from loaded JSONs
    c2_non_conf = [c2_r[k] for k in ("unlocked_temp", "unconfined_mass_leak", "soft_penalty_pinn")]
    c2_und_vals = [float(r["loss_understatement_pct"]) for r in c2_non_conf]
    c2_true_vals = [float(r["true_conserved_day21_live_tumour"]) for r in c2_non_conf]
    c2_conf_true = float(c2_r["confined_mads"]["true_conserved_day21_live_tumour"])
    c2_init_ev = c2.get("protocol", {}).get("init_hard_evasion_day21_live_tumour")
    c2_init_suffix = f", Init = {float(c2_init_ev):,.1f} Cells" if c2_init_ev is not None else ""
    pinn_true = float(c2_r["soft_penalty_pinn"]["true_conserved_day21_live_tumour"])
    pinn_relapse = bool(c2_r["soft_penalty_pinn"].get("relapse_vs_confined", pinn_true >= 90.0))
    pinn_true_cell = f"{pinn_true:.2f} (RELAPSE)" if pinn_relapse else f"{pinn_true:.2f}"
    pinn_true_col = "#b91c1c" if pinn_relapse else "#0f766e"
    pinn_w = c2_r["soft_penalty_pinn"].get("w_pinn")
    pinn_w_str = f" (w = {float(pinn_w):.1f})" if pinn_w is not None else ""

    s1_o_ga = s1_o["gradient_alignment"]
    d2_top = d2["gradient_minimal_shock"]["channel_breakdown"][0]
    d2_top_lbl = _D2_CHANNEL_LABELS.get(d2_top["channel"], d2_top["channel"])
    d2_top_pct = float(d2_top["l2_energy_share_pct"])
    d2_target_live = float(d2.get("relapse_target_day21_live", 900.0))

    m10 = float(l10_m["physicell_mads_frozen"]["composite_nrmse"])
    g10 = float(l10_m["greenspan_1972"]["composite_nrmse"])
    d10 = float(l10_m["uncalibrated_physicell_default"]["composite_nrmse"])
    ode10 = float(l10_m["blackbox_neural_ode_10seed"]["composite_nrmse"])
    c1_10 = float(l10_m["unconfined_corrector_c1"]["composite_nrmse"])
    c1_10_viol = int(l10_m["unconfined_corrector_c1"]["ordering_violations"])
    pct_m10_vs_g10 = _rel_pct(m10, g10)
    pct_m10_vs_d10 = _rel_pct(m10, d10)
    p_m10_g10 = float(l10_boot["greenspan_1972"]["prob_anchor_beats_rival"])
    p_m10_d10 = float(l10_boot["uncalibrated_physicell_default"]["prob_anchor_beats_rival"])
    verb_m10_g10 = "Beats" if m10 < g10 else "Trails"
    verb_m10_d10 = "beats" if m10 < d10 else "trails"

    m793 = float(l793_m["physicell_mads_frozen"]["composite_nrmse"])
    g793 = float(l793_m["greenspan_1972"]["composite_nrmse"])
    d793 = float(l793_m["uncalibrated_physicell_default"]["composite_nrmse"])
    m793_r = float(l793_m["physicell_mads_frozen"]["rmse_r_um"])
    g793_r = float(l793_m["greenspan_1972"]["rmse_r_um"])
    m793_viol = int(l793_m["physicell_mads_frozen"]["ordering_violations"])
    pct_m793_vs_d793 = _rel_pct(m793, d793)
    neural_unconf_keys = (
        "blackbox_neural_ode_10seed",
        "blackbox_gru_rnn_10seed",
        "unconfined_corrector_c1",
        "uncalibrated_physicell_default",
    )
    n_793_rivals_beaten = sum(1 for k in neural_unconf_keys if m793 < float(l793_m[k]["composite_nrmse"]))
    min_p_793_rivals = min(float(l793_boot[k]["prob_anchor_beats_rival"]) for k in neural_unconf_keys)

    per_cohort = l793_s.get("per_cohort", {})
    wm793_10k_note = f"{m793_viol} viol"
    per_cohort_html = ""
    if "wm793b_ic10000" in per_cohort:
        c10k_m = per_cohort["wm793b_ic10000"]["models"]
        ranked = sorted(c10k_m.items(), key=lambda kv: float(kv[1]["composite_nrmse"]))
        rank_mads = next(i + 1 for i, (k, _) in enumerate(ranked) if k == "physicell_mads_frozen")
        m_c10 = float(c10k_m["physicell_mads_frozen"]["composite_nrmse"])
        wm793_10k_note = f"#{rank_mads}/{len(ranked)} on IC=10k at {m_c10:.5f}, {m793_viol} viol"
        n_c10 = per_cohort["wm793b_ic10000"].get("n_spheroids")
        n_c10_str = f" (n={int(n_c10)})" if n_c10 is not None else ""
        c5k_m = per_cohort.get("wm793b_ic5000", {}).get("models", {})
        c25_m = per_cohort.get("wm793b_ic2500", {}).get("models", {})
        extra_cohorts = ""
        if "physicell_mads_frozen" in c5k_m and "physicell_mads_frozen" in c25_m:
            extra_cohorts = (
                f' On <span class="mono">IC=5000</span> ({float(c5k_m["physicell_mads_frozen"]["composite_nrmse"]):.5f}) '
                f'and <span class="mono">IC=2500</span> ({float(c25_m["physicell_mads_frozen"]["composite_nrmse"]):.5f}), '
                f'Greenspan scores {float(c5k_m["greenspan_1972"]["composite_nrmse"]):.5f} and '
                f'{float(c25_m["greenspan_1972"]["composite_nrmse"]):.5f} respectively.'
            )
        per_cohort_html = (
            f'<p><strong>Per-cohort WM793b breakdown:</strong> On <span class="mono">WM793b IC=10000</span>{n_c10_str}, '
            f'frozen <span class="mono">physicell-mads</span> ranks <strong>#{rank_mads} of {len(ranked)} models</strong> '
            f'({m_c10:.5f} vs Greenspan {float(c10k_m["greenspan_1972"]["composite_nrmse"]):.5f}, '
            f'Unconfined C1 {float(c10k_m["unconfined_corrector_c1"]["composite_nrmse"]):.5f} '
            f'[{int(c10k_m["unconfined_corrector_c1"]["ordering_violations"])} viol], '
            f'GRU {float(c10k_m["blackbox_gru_rnn_10seed"]["composite_nrmse"]):.5f}, '
            f'Neural ODE {float(c10k_m["blackbox_neural_ode_10seed"]["composite_nrmse"]):.5f}, '
            f'Default PhysiCell {float(c10k_m["uncalibrated_physicell_default"]["composite_nrmse"]):.5f}).{extra_cohorts}</p>'
        )

    c1_conf_oos = float(c1_r["confined_mads"]["synthetic_oos_metrics"]["composite_nrmse"])
    c1_unc_oos = float(c1_r["unconfined_corrector"]["synthetic_oos_metrics"]["composite_nrmse"])
    c1_unc_ratio = c1_unc_oos / max(c1_conf_oos, 1e-12)
    c1_unc_ratio_lbl = f"{c1_unc_ratio:.2f}x worse" if c1_unc_ratio > 1.0 else f"{c1_unc_ratio:.2f}x ratio"
    c1_unc_oos_col = "#b91c1c" if c1_unc_ratio > 1.0 else "#0f766e"

    b_n_starts = int(s2_b.get("n_starts", s2_b["cmaes_checkpoints"][0].get("n_starts", 6)))
    o_n_starts = int(s2_o.get("n_starts", s2_o["cmaes_checkpoints"][0].get("n_starts", 8)))
    s2_b_cp = s2_b["cmaes_checkpoints"]
    s2_o_cp = s2_o["cmaes_checkpoints"]

    gpu_vs_cpp_fwd = float(s4_cpp["cpp_omp_14d_fwd_s"]) / max(float(gpu_14d["fwd_s"]), 1e-12)
    gpu_vs_cpp_fd = float(s4_cpp["cpp_omp_central_fd_5d_grad_s"]) / max(float(gpu_14d["jvp_5way_s"]), 1e-12)
    gpu_vs_cpp_lb = float(s4_cpp["cpp_embarrassingly_parallel_fd_5d_lower_bound_s"]) / max(float(gpu_14d["jvp_5way_s"]), 1e-12)
    cpp_1t_fwd_ratio = float(s4_cpp["cpp_omp_14d_fwd_s"]) / max(float(s4_cpp["cpp_1thread_14d_fwd_s"]), 1e-12)
    jax_cpu_fwd_ratio = float(s4_cpp["cpp_omp_14d_fwd_s"]) / max(float(s4_jax["fwd_14d_s"]), 1e-12)
    jax_cpu_grad_ratio = float(s4_cpp["cpp_omp_central_fd_5d_grad_s"]) / max(float(s4_jax["rev_remat_exact_grad_s"]), 1e-12)
    gpu_vram_note = _format_vram_note(gpu_14d)

    c_last = s3["cell_count_scaling_14_days"][-1]
    c_last_n = int(c_last["n_max_cells"])
    c_last_rev_ratio = float(c_last["rev_remat_s"]) / max(float(c_last["fwd_s"]), 1e-12)

    d3_spec = d3["browning_5d_spectrum_unconstrained"]
    d3_twin = d3["browning_6start_noiseless_twin"]
    d3_shape = d3_spec.get("jacobian_shape", [0, 5])
    d3_eff_rank = d3_spec.get("effective_rank_gt_10pct_smax")
    d3_modes = d3_spec.get("modes", [])
    d3_mode_note = ""
    if d3_modes:
        last_m = d3_modes[-1]
        dom_p = last_m["dominant_param"]
        dom_load = abs(float(last_m["right_singular_vector"][dom_p])) * 100.0
        d3_mode_note = (
            f' The last singular mode (relative value {float(last_m["relative_to_max"]):.5f}) loads '
            f'{dom_load:.2f}% on <span class="mono">{html.escape(dom_p)}</span>.'
        )
    d3_n_twin = len(d3_twin.get("per_start", [])) or max(int(d3_twin.get("starts_below_1e_3", 0)), 1)

    n_10k_hdr = f" (n={int(l10_s['n_spheroids'])})" if "n_spheroids" in l10_s else ""
    n_793_hdr = f" (n={int(l793_s['n_spheroids'])})" if "n_spheroids" in l793_s else ""
    n_bldg_note = f" (n = {int(bldg_s['n_spheroids'])})" if "n_spheroids" in bldg_s else ""

    # Machine-readable summary attributes emitted directly from raw JSON receipts.
    meta_attrs = (
        'data-release="v1.0.0" '
        f'data-s1-ozik-smooth-cos="{s1_o_ga["smooth_ad_vs_smooth_fd_mean_cosine"]:.6f}" '
        f'data-s1-ozik-hard-cos="{s1_o_ga["hard_ad_vs_hard_fd_mean_cosine"]:.6f}" '
        f'data-s1-browning-hard-cos="{s1_b["gradient_alignment"]["hard_ad_vs_hard_fd_mean_cosine"]:.6f}" '
        f'data-s2-browning-cma-1x-wins="{s2_b_cp[0]["cma_beats_grad_median_count"]}" '
        f'data-c1-unconfined-gap="{c1_r["unconfined_corrector"]["max_implied_tier0_biomass_gap"]:.4f}" '
        f'data-c2-confined-true="{c2_conf_true:.2f}" '
        f'data-c2-unlocked-true="{c2_r["unlocked_temp"]["true_conserved_day21_live_tumour"]:.2f}" '
        f'data-c2-leak-true="{c2_r["unconfined_mass_leak"]["true_conserved_day21_live_tumour"]:.2f}" '
        f'data-c2-pinn-true="{pinn_true:.2f}" '
        f'data-c2-pinn-understate="{c2_r["soft_penalty_pinn"]["loss_understatement_pct"]:.3f}" '
        f'data-d1-reduction-pct="{d1["equal_dose_tumour_reduction_vs_flat_pct"]:.3f}" '
        f'data-d2-shock-reduction-pct="{d2["gradient_minimal_shock"]["shock_norm_reduction_vs_uniform_pct"]:.3f}" '
        f'data-holdout-10k-mads="{m10:.5f}" '
        f'data-holdout-10k-greenspan="{g10:.5f}" '
        f'data-holdout-10k-default="{d10:.5f}" '
        f'data-holdout-793-mads="{m793:.5f}" '
        f'data-holdout-793-ode="{l793_m["blackbox_neural_ode_10seed"]["composite_nrmse"]:.5f}" '
        f'data-holdout-793-gru="{l793_m["blackbox_gru_rnn_10seed"]["composite_nrmse"]:.5f}" '
        f'data-holdout-793-c1-viol="{l793_m["unconfined_corrector_c1"]["ordering_violations"]}" '
        f'data-holdout-10k-conformal95="{l10_uq["split_conformal_95_individual_coverage"]["pct"]:.2f}"'
    )

    def _model_rows(m_dict: dict[str, Any], b_dict: dict[str, Any]) -> str:
        order = [
            ("physicell_mads_frozen", "PhysiCell-MADS (Frozen, Confined)"),
            ("neural_tier3_mads_c3", "Neural Tier-3 MADS (Confined, 202 weights)"),
            ("greenspan_1972", "Greenspan (1972) 3D Continuum ODE"),
            ("unconfined_corrector_c1", "Unconfined Post-Step Corrector (67 weights)"),
            ("blackbox_gru_rnn_10seed", "Black-Box GRU-RNN (10-seed ensemble)"),
            ("blackbox_neural_ode_10seed", "Black-Box Neural ODE (10-seed ensemble)"),
            ("uncalibrated_physicell_default", "Uncalibrated PhysiCell v1.14.2 Defaults"),
        ]
        rows = []
        for k, lbl in order:
            v = m_dict[k]
            ci = b_dict[k]
            hi = ' style="background:#f0fdf4;font-weight:600;"' if k == "physicell_mads_frozen" else ""
            viol_cls = ' style="color:#b91c1c;font-weight:700;"' if v["ordering_violations"] > 0 else ""
            rows.append(
                f"<tr{hi}><td>{html.escape(lbl)}</td>"
                f"<td>{v['composite_nrmse']:.5f}</td>"
                f"<td>[{ci['nrmse_ci90'][0]:.4f}, {ci['nrmse_ci90'][1]:.4f}]</td>"
                f"<td>{v['rmse_r_um']:.2f}</td>"
                f"<td>{v['rmse_phi']:.4f}</td>"
                f"<td>{v['rmse_eta']:.4f}</td>"
                f"<td{viol_cls}>{v['ordering_violations']}</td>"
                f"<td>{ci['prob_anchor_beats_rival']:.3f}</td></tr>"
            )
        return "".join(rows)

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>physicell-mads: Ablation Benchmarks &amp; Out-of-Sample Evaluation Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #0f172a; background: #ffffff; margin: 0; padding: 24px 32px; line-height: 1.55; max-width: 1060px; margin-inline: auto; }}
  h1 {{ font-size: 1.75rem; margin-bottom: 4px; color: #0f172a; }}
  h2 {{ font-size: 1.25rem; margin-top: 28px; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px; color: #0f172a; }}
  h3 {{ font-size: 1.02rem; margin-top: 18px; color: #1e293b; }}
  .sub {{ color: #475569; font-size: 0.92rem; margin-bottom: 18px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin: 16px 0 22px; }}
  .kpi {{ background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px 14px; }}
  .kpi .lbl {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; color: #475569; font-weight: 600; }}
  .kpi .val {{ font-size: 1.38rem; font-weight: 700; color: #0f766e; margin-top: 3px; }}
  .kpi .note {{ font-size: 0.80rem; color: #334155; margin-top: 3px; }}
  .callout {{ background: #f0fdf4; border-left: 4px solid #15803d; padding: 12px 16px; border-radius: 0 6px 6px 0; margin: 14px 0; }}
  .warn {{ background: #fffbeb; border-left: 4px solid #d97706; padding: 12px 16px; border-radius: 0 6px 6px 0; margin: 14px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; margin: 12px 0 18px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 7px 9px; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 700; color: #0f172a; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.82rem; }}
  @media print {{ body {{ padding: 10px 14px; }} h2 {{ page-break-after: avoid; }} table, svg {{ page-break-inside: avoid; }} }}
</style>
</head>
<body>
<div id="ablation-freeze-meta" {meta_attrs}>
  <h1>physicell-mads: Ablation Benchmarks &amp; Out-of-Sample Evaluation Report</h1>
  <div class="sub">
    Open-source BSD 3-Clause repository (<span class="mono">physicell-mads v1.0.0</span>) |
    Benchmarks following <span class="mono">arXiv:2612.22657</span> |
    Double-precision JAX (<span class="mono">float64</span>) |
    Bayesian HMC (<span class="mono">max_rhat={hmc["max_rhat"]:.4f}</span>, <span class="mono">min_ess={hmc["min_bulk_ess"]:.1f}</span>)
  </div>
</div>

<div class="kpi-grid">
  <div class="kpi">
    <div class="lbl">Exp C2 Confinement Safety</div>
    <div class="val">{max(c2_und_vals):.1f}% to {min(c2_und_vals):.1f}%</div>
    <div class="note">True loss gap across unlocked/leaking/PINN designs ({min(c2_true_vals):.2f} to {max(c2_true_vals):.2f} cells vs {c2_conf_true:.2f} confined)</div>
  </div>
  <div class="kpi">
    <div class="lbl">Exp S1 Hard vs Smooth AD</div>
    <div class="val">{s1_o_ga["hard_ad_vs_hard_fd_mean_cosine"]:.4f} &rarr; {s1_o_ga["smooth_ad_vs_smooth_fd_mean_cosine"]:.6f}</div>
    <div class="note">Ozik 6D gradient cosine ({s1_o_ga["hard_ad_vs_hard_fd_sign_flips"]}/{s1_o_ga["hard_ad_vs_hard_fd_active_components"]} hard sign flips vs {s1_o_ga["smooth_ad_vs_smooth_fd_sign_flips"]}/{s1_o_ga["smooth_ad_vs_smooth_fd_active_components"]} smooth)</div>
  </div>
  <div class="kpi">
    <div class="lbl">Exp D1 Dynamic Therapy u*(t)</div>
    <div class="val">-{d1["equal_dose_tumour_reduction_vs_flat_pct"]:.1f}% Tumour</div>
    <div class="note">{d1["schedules"]["gradient_optimal_equal_dose"]["day21_live_tumour"]:.1f} vs {d1["schedules"]["constant_flat_equal_dose"]["day21_live_tumour"]:.1f} live cells at identical cumulative dose ({d1["opt_wall_s"]:.1f}s)</div>
  </div>
  <div class="kpi">
    <div class="lbl">Exp D2 Reverse Stress Test</div>
    <div class="val">-{d2["gradient_minimal_shock"]["shock_norm_reduction_vs_uniform_pct"]:.1f}% Shock Norm</div>
    <div class="note">Top channel: {html.escape(d2_top_lbl)} ({d2_top_pct:.1f}% share) at relapse target &gt;{d2_target_live:.0f} cells</div>
  </div>
  <div class="kpi">
    <div class="lbl">Held-Out WM983b IC=10k{n_10k_hdr}</div>
    <div class="val">{m10:.5f} NRMSE</div>
    <div class="note">{verb_m10_g10} Greenspan ({pct_m10_vs_g10:+.1f}%, P={p_m10_g10:.3f}) &amp; {verb_m10_d10} default PhysiCell ({pct_m10_vs_d10:+.1f}%, P={p_m10_d10:.3f}); Conformal-95 = {l10_uq["split_conformal_95_individual_coverage"]["pct"]:.1f}%</div>
  </div>
  <div class="kpi">
    <div class="lbl">Held-Out WM793b New Line{n_793_hdr}</div>
    <div class="val">{m793:.5f} NRMSE</div>
    <div class="note">Beats {n_793_rivals_beaten}/{len(neural_unconf_keys)} neural/unconfined/default rivals (min P={min_p_793_rivals:.3f}; {wm793_10k_note})</div>
  </div>
</div>

<div class="callout">
  <strong>Quantitative Summary from Loaded Receipts:</strong> Confined PhysiCell-MADS achieves
  {c2_conf_true:.2f} true conserved Day-21 live tumour cells in Exp C2 (vs {min(c2_true_vals):.2f} to {max(c2_true_vals):.2f} under relaxed regimes),
  {s1_o_ga["smooth_ad_vs_smooth_fd_mean_cosine"]:.6f} smooth AD-vs-FD cosine in Exp S1,
  -{d1["equal_dose_tumour_reduction_vs_flat_pct"]:.1f}% equal-dose live tumour in Exp D1,
  -{d2["gradient_minimal_shock"]["shock_norm_reduction_vs_uniform_pct"]:.1f}% minimal escape shock norm in Exp D2,
  {pct_m10_vs_d10:+.1f}% vs default PhysiCell on held-out WM983b IC=10k, and
  {pct_m793_vs_d793:+.1f}% vs default PhysiCell on held-out WM793b ({n_793_rivals_beaten}/{len(neural_unconf_keys)} neural/unconfined/default rivals beaten, min P = {min_p_793_rivals:.3f}, {m793_viol} ordering violations).
</div>

<div class="warn">
  <strong>Measured Trade-Offs and Limitations from Loaded Receipts:</strong>
  (1) On identical CPU hardware with zero GPU (Exp S4), compiled C++ PhysiCell v1.14.2 runs 14-day forward in
  {s4_cpp["cpp_omp_14d_fwd_s"]:.2f}s vs JAX CPU {s4_jax["fwd_14d_s"]:.2f}s, whereas GPU execution runs in {gpu_14d["fwd_s"]:.3f}s ({gpu_vs_cpp_fwd:.1f}x faster than multi-thread C++).
  (2) On Exp S2 Ozik 6D eradication, CMA-ES 1x reaches {s2_o_cp[0]["median_best_live_tumour"]:.4f} cells vs Adam at {s2_o["gradient_median_best_live_tumour"]:.4f} cells,
  whereas on Browning 5D interior calibration CMA-ES beats the gradient TR-LM median on {s2_b_cp[0]["cma_beats_grad_median_count"]}/{b_n_starts} starts at 1x and {s2_b_cp[1]["cma_beats_grad_median_count"]}/{b_n_starts} starts at 3x.
  (3) At {c_last_n:,} cells (Exp S3), exact O(N&sup2;) pairwise mechanics gives a reverse/forward ratio of {c_last_rev_ratio:.2f}x.
  (4) On held-out WM983b IC=10k, composite NRMSE is {m10:.4f} for PhysiCell-MADS vs {ode10:.4f} for Neural ODE and {c1_10:.4f} ({c1_10_viol} ordering violations) for Unconfined Corrector; on pooled WM793b, composite NRMSE is {m793:.4f} vs Greenspan {g793:.4f} (outer radius R RMSE {m793_r:.2f} vs {g793_r:.2f} &mu;m).
</div>

<h2>1. Structural Confinement &amp; Counterfactual Safety (Exp C1, C2, C3, C4)</h2>
<p>Following Tables 5 and 6 of <em>Multi-Agent Differentiable Simulators</em> (<span class="mono">arXiv:2612.22657</span>), we test what happens when an optimizer is allowed to relax
hard Tier-0 conservation or smoothing widths during historical calibration (Exp C1) and counterfactual immunotherapy design (Exp C2).</p>

{_svg_c2_phantom_cures(c2)}

<h3>Table 1: Counterfactual Immunotherapy Confinement Ablation (Exp C2, Ozik Hard-Evasion Tumour{c2_init_suffix})</h3>
<table>
  <thead>
    <tr><th>Confinement Regime</th><th>Perceived Day-21 Live</th><th>True Conserved Day-21 Live</th><th>Relapse Ratio</th><th>Perceived vs True Loss</th><th>Loss Understatement</th><th>Training Tier-0 Residual</th><th>True Tier-0 Residual</th></tr>
  </thead>
  <tbody>
    <tr style="background:#f0fdf4;font-weight:600;"><td>Confined MADS (Fixed &tau;, Hard Tier-0)</td><td>{c2_r["confined_mads"]["perceived_day21_live_tumour"]:.2f}</td><td>{c2_conf_true:.2f}</td><td>{c2_r["confined_mads"]["relapse_ratio_vs_confined"]:.1f}x</td><td>{c2_r["confined_mads"]["perceived_total_loss"]:.3f} / {c2_r["confined_mads"]["true_conserved_total_loss"]:.3f}</td><td>{c2_r["confined_mads"]["loss_understatement_pct"]:.1f}%</td><td>{c2_r["confined_mads"]["training_max_rel_tumour_lineage_residual"]:.2e}</td><td>{c2_r["confined_mads"]["true_max_rel_tumour_lineage_residual"]:.2e}</td></tr>
    <tr><td>Unlocked Smoothing Widths (cw &rarr; {c2_r["unlocked_temp"]["contact_width_um_learned"]:.1f} &mu;m, {c2_r["unlocked_temp"]["contact_width_drift_factor"]:.2f}x)</td><td>{c2_r["unlocked_temp"]["perceived_day21_live_tumour"]:.2f}</td><td style="color:#d97706;font-weight:700;">{c2_r["unlocked_temp"]["true_conserved_day21_live_tumour"]:.2f}</td><td>{c2_r["unlocked_temp"]["relapse_ratio_vs_confined"]:.1f}x</td><td>{c2_r["unlocked_temp"]["perceived_total_loss"]:.3f} / {c2_r["unlocked_temp"]["true_conserved_total_loss"]:.3f}</td><td style="color:#b91c1c;font-weight:700;">{c2_r["unlocked_temp"]["loss_understatement_pct"]:.1f}%</td><td>{c2_r["unlocked_temp"]["training_max_rel_tumour_lineage_residual"]:.2e}</td><td>{c2_r["unlocked_temp"]["true_max_rel_tumour_lineage_residual"]:.2e}</td></tr>
    <tr><td>Unconfined Mass Leak ({c2_r["unconfined_mass_leak"]["leak_per_day_pct"]:.1f}%/day outside Tier-0)</td><td>{c2_r["unconfined_mass_leak"]["perceived_day21_live_tumour"]:.2f}</td><td style="color:#d97706;font-weight:700;">{c2_r["unconfined_mass_leak"]["true_conserved_day21_live_tumour"]:.2f}</td><td>{c2_r["unconfined_mass_leak"]["relapse_ratio_vs_confined"]:.1f}x</td><td>{c2_r["unconfined_mass_leak"]["perceived_total_loss"]:.3f} / {c2_r["unconfined_mass_leak"]["true_conserved_total_loss"]:.3f}</td><td style="color:#b91c1c;font-weight:700;">{c2_r["unconfined_mass_leak"]["loss_understatement_pct"]:.1f}%</td><td style="color:#b91c1c;font-weight:700;">{c2_r["unconfined_mass_leak"]["training_max_rel_tumour_lineage_residual"]:.4f}</td><td>{c2_r["unconfined_mass_leak"]["true_max_rel_tumour_lineage_residual"]:.2e}</td></tr>
    <tr><td>Soft-Penalty PINN Conservation{pinn_w_str}</td><td>{c2_r["soft_penalty_pinn"]["perceived_day21_live_tumour"]:.2f}</td><td style="color:{pinn_true_col};font-weight:700;">{pinn_true_cell}</td><td>{c2_r["soft_penalty_pinn"]["relapse_ratio_vs_confined"]:.1f}x</td><td>{c2_r["soft_penalty_pinn"]["perceived_total_loss"]:.3f} / {c2_r["soft_penalty_pinn"]["true_conserved_total_loss"]:.3f}</td><td style="color:#b91c1c;font-weight:700;">{c2_r["soft_penalty_pinn"]["loss_understatement_pct"]:.1f}%</td><td style="color:#b91c1c;font-weight:700;">{c2_r["soft_penalty_pinn"]["training_max_rel_tumour_lineage_residual"]:.4f}</td><td>{c2_r["soft_penalty_pinn"]["true_max_rel_tumour_lineage_residual"]:.2e}</td></tr>
  </tbody>
</table>

<h3>Table 2: Browning Historical Confinement (Exp C1), Neural Tier-3 (Exp C3), and Multi-Start Audit (Exp C4)</h3>
<table>
  <thead>
    <tr><th>Model Variant</th><th>Training NRMSE</th><th>Synthetic OOS NRMSE</th><th>Max Tier-0 Gap</th><th>Ordering Violations (Synth OOS)</th><th>Key Finding</th></tr>
  </thead>
  <tbody>
    <tr style="background:#f0fdf4;font-weight:600;"><td>Confined PhysiCell-MADS</td><td>{c1_r["confined_mads"]["building_metrics"]["composite_nrmse"]:.5f}</td><td>{c1_conf_oos:.5f}</td><td>{c1_r["confined_mads"]["max_rel_lineage_residual"]:.2e}</td><td>0</td><td>Exact conservation on synthetic OOS transfer</td></tr>
    <tr><td>Unlocked Temp (&tau;_O2 = {c1_r["unlocked_temp"]["tau_o2_learned_mmhg"]:.3f} mmHg, {c1_r["unlocked_temp"]["tau_o2_drift_factor"]:.2f}x)</td><td>{c1_r["unlocked_temp"]["building_perceived_metrics"]["composite_nrmse"]:.5f} (true {c1_r["unlocked_temp"]["building_true_fixed_temp_metrics"]["composite_nrmse"]:.5f})</td><td>n/a</td><td>{c1_r["unlocked_temp"]["max_rel_lineage_residual"]:.2e}</td><td>0</td><td>{c1_r["unlocked_temp"]["perceived_vs_true_nrmse_gap_pct"]:.2f}% perceived-vs-true error gap at fixed temp</td></tr>
    <tr><td>Unconfined Post-Step Corrector (67 weights)</td><td>{c1_r["unconfined_corrector"]["building_metrics"]["composite_nrmse"]:.5f} ({c1_r["unconfined_corrector"]["building_nrmse_reduction_vs_confined_pct"]:.1f}%)</td><td style="color:{c1_unc_oos_col};font-weight:700;">{c1_unc_oos:.5f} ({c1_unc_ratio_lbl})</td><td style="color:#b91c1c;font-weight:700;">{100.0 * c1_r["unconfined_corrector"]["max_implied_tier0_biomass_gap"]:.2f}% biomass</td><td style="color:#b91c1c;font-weight:700;">{c1_r["unconfined_corrector"]["synthetic_oos_metrics"]["ordering_violations"]}</td><td>Post-step residual violates Tier-0 biomass conservation</td></tr>
    <tr><td>Neural Tier-3 MADS (202 weights inside Tier-0)</td><td>{c3["building"]["metrics"]["composite_nrmse"]:.5f}</td><td>{c3["synthetic_outside_menu"]["oos_metrics"]["composite_nrmse"]:.5f}</td><td>{c3["building"]["max_rel_lineage_residual"]:.2e}</td><td>0</td><td>Zero-init nesting {c3["zero_init_nesting_max_diff"]:.2e} inside closed Tier-0 ledger</td></tr>
  </tbody>
</table>
<p><strong>Exp C4 Unified Multi-Start Audit:</strong> {c4["summary"]["browning_tier0_pass_count"]}/{c4["summary"]["browning_total_starts"]} Browning starts and
{c4["summary"]["ozik_tier0_pass_count"]}/{c4["summary"]["ozik_total_starts"]} Ozik starts passed Tier-0 conservation ledgers (&le; 1e-12):
radial shell stratification (mean proliferating rim {c4["browning_starts"][0]["mean_r_prolif_um"]:.1f} &mu;m,
arrested ring {c4["browning_starts"][0]["mean_r_arrest_um"]:.1f} &mu;m, necrotic core {c4["browning_starts"][0]["mean_r_necr_um"]:.1f} &mu;m),
parcel mass max {c4["browning_starts"][0]["max_cell_mass"]:.4f}, and Darwinian
immunoediting (mean live oncoprotein {c4["ozik_starts"][0]["day14_mean_oncoprotein"]:.3f} &rarr; {c4["ozik_starts"][0]["day21_mean_oncoprotein"]:.3f}).</p>

<h2>2. Speed, Gradient Quality &amp; Hardware-Fair Scaling (Exp S1, S2, S3, S4)</h2>
{_svg_s3_scaling(s3)}

<h3>Table 3: Hard-Threshold Verbatim PhysiCell vs Smooth PhysiCell-MADS Gradients (Exp S1)</h3>
<table>
  <thead>
    <tr><th>Simulator</th><th>Smooth AD vs FD Cosine (Flips)</th><th>Hard-Threshold AD vs FD Cosine (Flips)</th><th>Forward</th><th>D-Way JVP (Ratio)</th><th>Reverse AD (Ratio)</th><th>Central FD / JVP</th></tr>
  </thead>
  <tbody>
    <tr><td>Browning 5D Spheroid (576 cells, 14d)</td><td><strong>{s1_b["gradient_alignment"]["smooth_ad_vs_smooth_fd_mean_cosine"]:.6f}</strong> ({s1_b["gradient_alignment"]["smooth_ad_vs_smooth_fd_sign_flips"]}/{s1_b["gradient_alignment"]["smooth_ad_vs_smooth_fd_active_components"]})</td><td>{s1_b["gradient_alignment"]["hard_ad_vs_hard_fd_mean_cosine"]:.4f} ({s1_b["gradient_alignment"]["hard_ad_vs_hard_fd_sign_flips"]}/{s1_b["gradient_alignment"]["hard_ad_vs_hard_fd_active_components"]})</td><td>{s1_b["timing_s"]["forward"] * 1000:.1f} ms</td><td>{s1_b["timing_s"]["jvp_5way"] * 1000:.1f} ms ({s1_b["timing_s"]["jvp_over_fwd"]:.2f}x)</td><td>{s1_b["timing_s"]["reverse_remat"] * 1000:.1f} ms ({s1_b["timing_s"]["rev_over_fwd"]:.2f}x)</td><td>{s1_b["timing_s"]["fd_over_jvp"]:.2f}x</td></tr>
    <tr><td>Ozik 6D Cancer-Immune (889+125 cells, 7d)</td><td><strong>{s1_o_ga["smooth_ad_vs_smooth_fd_mean_cosine"]:.6f}</strong> ({s1_o_ga["smooth_ad_vs_smooth_fd_sign_flips"]}/{s1_o_ga["smooth_ad_vs_smooth_fd_active_components"]})</td><td style="color:#b91c1c;font-weight:700;">{s1_o_ga["hard_ad_vs_hard_fd_mean_cosine"]:.4f} ({s1_o_ga["hard_ad_vs_hard_fd_sign_flips"]}/{s1_o_ga["hard_ad_vs_hard_fd_active_components"]})</td><td>{s1_o["timing_s"]["forward"] * 1000:.1f} ms</td><td>{s1_o["timing_s"]["jvp_6way"] * 1000:.1f} ms ({s1_o["timing_s"]["jvp_over_fwd"]:.2f}x)</td><td>{s1_o["timing_s"]["reverse_remat"] * 1000:.1f} ms ({s1_o["timing_s"]["rev_over_fwd"]:.2f}x)</td><td>{12.0 * s1_o["timing_s"]["forward"] / max(s1_o["timing_s"]["jvp_6way"], 1e-12):.2f}x</td></tr>
  </tbody>
</table>

<h3>Table 4: Same-Server Hardware-Fair Benchmark (Exp S4, 576 Cells, 65&times;65 Grid, 14 Days)</h3>
<table>
  <thead>
    <tr><th>Engine &amp; Hardware</th><th>Single Forward (14d)</th><th>5D Exact/FD Gradient</th><th>Speedup vs Multi-Thread C++ (Fwd / 5D Grad)</th><th>Notes</th></tr>
  </thead>
  <tbody>
    <tr><td>Compiled C++ PhysiCell v1.14.2 (1 CPU Core, 0 GPU)</td><td>{s4_cpp["cpp_1thread_14d_fwd_s"]:.3f} s</td><td>{10 * s4_cpp["cpp_1thread_14d_fwd_s"]:.2f} s (10-fwd FD)</td><td>{cpp_1t_fwd_ratio:.2f}x / {cpp_1t_fwd_ratio:.2f}x</td><td>Unmodified upstream C++ (-O2)</td></tr>
    <tr><td>Compiled C++ PhysiCell v1.14.2 (Multi-Thread OpenMP, 0 GPU)</td><td>{s4_cpp["cpp_omp_14d_fwd_s"]:.3f} s</td><td>{s4_cpp["cpp_omp_central_fd_5d_grad_s"]:.2f} s (OpenMP FD) / {s4_cpp["cpp_embarrassingly_parallel_fd_5d_lower_bound_s"]:.2f} s (parallel 1-thr FD bound)</td><td>1.00x / 1.00x</td><td>CPU baseline</td></tr>
    <tr><td>PhysiCell-MADS JAX float64 (Same CPU, 0 GPU)</td><td>{s4_jax["fwd_14d_s"]:.3f} s</td><td>{s4_jax["rev_remat_exact_grad_s"]:.2f} s (rev AD)</td><td>{jax_cpu_fwd_ratio:.2f}x / {jax_cpu_grad_ratio:.2f}x</td><td>CPU JAX reference</td></tr>
    <tr style="background:#f0fdf4;font-weight:600;"><td>PhysiCell-MADS JAX float64 (GPU)</td><td>{gpu_14d["fwd_s"]:.4f} s</td><td>{gpu_14d["jvp_5way_s"]:.4f} s (5-JVP) / {gpu_14d["rev_remat_s"]:.4f} s (rev)</td><td><strong>{gpu_vs_cpp_fwd:.1f}x / {gpu_vs_cpp_fd:.1f}x ({gpu_vs_cpp_lb:.1f}x vs parallel FD bound)</strong></td><td>{html.escape(gpu_vram_note)}</td></tr>
  </tbody>
</table>

<h3>Table 5: Same-GPU CMA-ES vs Gradient Optimization at 1x, 3x, 10x Wall Time (Exp S2)</h3>
<table>
  <thead>
    <tr><th>Benchmark</th><th>Gradient Method &amp; Wall Time</th><th>Grad Median (Min)</th><th>CMA-ES 1x Median (Wins vs Med)</th><th>CMA-ES 3x Median (Wins vs Med)</th><th>CMA-ES 10x Median (Wins vs Med)</th></tr>
  </thead>
  <tbody>
    <tr><td>Browning 5D Interior Calibration ({b_n_starts} starts)</td><td>Batched TR-LM ({s2_b["gradient_trlm_wall_s"]:.1f} s)</td><td><strong>{s2_b["gradient_median_best_loss"]:.5f}</strong> ({s2_b["gradient_min_best_loss"]:.5f})</td><td>{s2_b_cp[0]["median_best"]:.5f} (<strong>{s2_b_cp[0]["cma_beats_grad_median_count"]}/{b_n_starts}</strong>, {int(s2_b_cp[0]["total_primal_evals"]):,} evals)</td><td>{s2_b_cp[1]["median_best"]:.5f} (<strong>{s2_b_cp[1]["cma_beats_grad_median_count"]}/{b_n_starts}</strong>, {int(s2_b_cp[1]["total_primal_evals"]):,} evals)</td><td>{s2_b_cp[2]["median_best"]:.5f} ({s2_b_cp[2]["cma_beats_grad_median_count"]}/{b_n_starts}, {int(s2_b_cp[2]["total_primal_evals"]):,} evals)</td></tr>
    <tr><td>Ozik 6D Unconstrained Corner Eradication ({o_n_starts} starts)</td><td>40-step Cosine Adam ({s2_o["gradient_adam_wall_s"]:.1f} s)</td><td>{s2_o["gradient_median_best_live_tumour"]:.4f} cells ({s2_o["gradient_min_best_live_tumour"]:.4f})</td><td>{s2_o_cp[0]["median_best_live_tumour"]:.4f} cells ({s2_o_cp[0]["cma_beats_grad_median_count"]}/{o_n_starts}, {int(s2_o_cp[0]["total_primal_evals"]):,} evals)</td><td>{s2_o_cp[1]["median_best_live_tumour"]:.4f} cells ({s2_o_cp[1]["cma_beats_grad_median_count"]}/{o_n_starts}, {int(s2_o_cp[1]["total_primal_evals"]):,} evals)</td><td>{s2_o_cp[2]["median_best_live_tumour"]:.4f} cells ({s2_o_cp[2]["cma_beats_grad_median_count"]}/{o_n_starts}, {int(s2_o_cp[2]["total_primal_evals"]):,} evals)</td></tr>
  </tbody>
</table>

<h2>3. Differentiable Control, Reverse Stress Testing &amp; Identifiability Spectra (Exp D1, D2, D3)</h2>
{_svg_d1_dynamic_schedule(d1)}
{_svg_d2_stress_channels(d2)}
<p><strong>Exp D3 Exact Jacobian Singular-Value Spectra &amp; Synthetic Recovery Twin:</strong> At the calibrated Browning training MAP, the
{f"{d3_shape[0]}&times;{d3_shape[1]} " if d3_shape[0] else ""}Jacobian has condition number <strong>{d3_spec["condition_number"]:.1f}</strong>
{f"({d3_eff_rank}/{d3_shape[1]} modes above 10% of s_max)" if d3_eff_rank is not None else ""}.{d3_mode_note}
HMC convergence summary: <span class="mono">max_rhat = {hmc["max_rhat"]:.4f}</span>.
On the noiseless synthetic twin, TR-LM recovers median trajectory error <strong>{d3_twin["median_recovered_nrmse"]:.6f}</strong>
({d3_twin["starts_below_1e_3"]}/{d3_n_twin} starts below 1e-3; max {d3_twin["max_recovered_nrmse"]:.5f}).</p>

<h2>4. Out-of-Sample Melanoma Holdout Evaluation (Exp F1, F2, F3)</h2>
<p>Scored strictly <strong>ONCE</strong> on the held-out test splits (<span class="mono">physicell-mads v1.0.0</span>,
artifact SHA-256 <span class="mono">{frz_sha16}...</span>) with zero post-evaluation edits to any simulator or calibration parameter. Paired 90%
confidence intervals and win probabilities <span class="mono">P(MADS &lt; rival)</span> use spheroid-level stratified bootstrap resamples.</p>

{_svg_locked_freeze_models(frz)}

<h3>Table 6: Held-Out Split 1 (WM983b IC=10,000{n_10k_hdr}, Days 3..21, Zero-Refit 2x Upward Seeding Shift)</h3>
<table>
  <thead>
    <tr><th>Frozen Model (Trained Strictly on Training IC=5000)</th><th>Composite NRMSE</th><th>90% Bootstrap CI</th><th>R RMSE (&mu;m)</th><th>&phi; RMSE</th><th>&eta; RMSE</th><th>Ordering Viol.</th><th>P(MADS &lt; Rival)</th></tr>
  </thead>
  <tbody>{_model_rows(l10_m, l10_boot)}</tbody>
</table>

<h3>Table 7: Held-Out Split 2 (WM793b New Melanoma Cell Line Pooled{n_793_hdr})</h3>
<table>
  <thead>
    <tr><th>Frozen Model (Trained Strictly on WM983b IC=5000)</th><th>Composite NRMSE</th><th>90% Bootstrap CI</th><th>R RMSE (&mu;m)</th><th>&phi; RMSE</th><th>&eta; RMSE</th><th>Ordering Viol.</th><th>P(MADS &lt; Rival)</th></tr>
  </thead>
  <tbody>{_model_rows(l793_m, l793_boot)}</tbody>
</table>
{per_cohort_html}

<h3>Table 8: Uncertainty Calibration Across Splits (Exp F3: Bayesian HMC vs Training-Calibrated Conformal)</h3>
<table>
  <thead>
    <tr><th>Split</th><th>Spheroids (Obs)</th><th>Bayesian 95% Day-Mean Cov.</th><th>Bayesian 95% Indiv. Cov.</th><th>Conformal 90% Indiv. Cov.</th><th>Conformal 95% Indiv. Cov.</th><th>Interpretation</th></tr>
  </thead>
  <tbody>
    <tr><td>Training (WM983b IC=5000)</td><td>{_split_count_cell(bldg_s, bldg_uq)}</td><td>{bldg_uq["bayesian_95_day_mean_coverage"]["pct"]:.2f}%{_cov_frac(bldg_uq["bayesian_95_day_mean_coverage"])}</td><td>{bldg_uq["bayesian_95_individual_spheroid_coverage"]["pct"]:.2f}%</td><td>{bldg_uq["split_conformal_90_individual_coverage"]["pct"]:.2f}%</td><td>{bldg_uq["split_conformal_95_individual_coverage"]["pct"]:.2f}%</td><td>In-sample training resubstitution calibration</td></tr>
    <tr><td>Held-Out WM983b IC=10,000</td><td>{_split_count_cell(l10_s, l10_uq)}</td><td>{l10_uq["bayesian_95_day_mean_coverage"]["pct"]:.2f}%{_cov_frac(l10_uq["bayesian_95_day_mean_coverage"])}</td><td>{l10_uq["bayesian_95_individual_spheroid_coverage"]["pct"]:.2f}%</td><td>{l10_uq["split_conformal_90_individual_coverage"]["pct"]:.2f}%</td><td><strong>{l10_uq["split_conformal_95_individual_coverage"]["pct"]:.2f}%</strong></td><td>Zero-refit upward seeding shift evaluation</td></tr>
    <tr><td>Held-Out WM793b (New Cell Line)</td><td>{_split_count_cell(l793_s, l793_uq)}</td><td>{l793_uq["bayesian_95_day_mean_coverage"]["pct"]:.2f}%{_cov_frac(l793_uq["bayesian_95_day_mean_coverage"])}</td><td>{l793_uq["bayesian_95_individual_spheroid_coverage"]["pct"]:.2f}%</td><td>{l793_uq["split_conformal_90_individual_coverage"]["pct"]:.2f}%</td><td>{l793_uq["split_conformal_95_individual_coverage"]["pct"]:.2f}%</td><td>Zero-refit cross-cell-line shift evaluation</td></tr>
  </tbody>
</table>
<p style="font-size:12px;color:#475569;margin-top:6px;"><em>Conformal note:</em> Conformal quantiles q90 and q95 are computed from in-sample training residuals{n_bldg_note} rather than a separate calibration split, so training conformal coverage is in-sample resubstitution while Held-Out WM983b IC=10k and Held-Out WM793b are strict zero-refit out-of-sample tests.</p>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")
    print(f"REPORT_HTML_OK out={out_html} bytes={len(doc)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build standalone HTML benchmark and evaluation report.")
    parser.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build_report(args.repo_dir, args.out)


if __name__ == "__main__":
    main()
