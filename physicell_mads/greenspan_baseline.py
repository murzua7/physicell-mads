"""Exact Greenspan (1972) / Browning et al. (2021) Eqs. (3)-(6) continuum spheroid rival.

Implements the published three-phase spherical ODE baseline verbatim from
``browning-2021-spheroids.md:272-295`` for head-to-head comparison against our
2D off-lattice PhysiCell-MADS simulator on identical Building and Checking splits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

from physicell_mads.browning_data import DaySummary, score_spheroid_rmse


@dataclass(frozen=True)
class GreenspanParams:
    """Four classical Greenspan (1972) / Browning (2021) continuum parameters."""

    s_per_day: float  # per-volume outer proliferation rate s [/day]
    q_ratio: float  # dimensionless Q in (0, 1)
    r_c_um: float  # critical necrosis onset radius R_c [um]
    gamma: float  # debris clearance / proliferation ratio lambda / s > 0


def greenspan_structure(r_um: float, q_ratio: float, r_c_um: float) -> tuple[float, float]:
    """Solve Browning (2021) Eqs. (5)-(6) for ``(phi, eta)`` at radius ``R`` to 1e-13."""
    if not (np.isfinite(r_um) and r_um > 0.0):
        raise ValueError(f"r_um must be finite and positive, got {r_um}")
    if not (0.0 < q_ratio < 1.0):
        raise ValueError(f"q_ratio must lie in (0, 1), got {q_ratio}")
    if not (np.isfinite(r_c_um) and r_c_um > 0.0):
        raise ValueError(f"r_c_um must be finite and positive, got {r_c_um}")

    # Phase 1: R <= Q * R_c -> fully cycling
    if r_um <= q_ratio * r_c_um:
        return 0.0, 0.0

    # Phase 2: Q * R_c < R <= R_c -> arrested core, no necrosis (Eq. 5)
    if r_um <= r_c_um:
        phi = float(np.sqrt(max(0.0, 1.0 - (q_ratio * r_c_um / r_um) ** 2)))
        return phi, 0.0

    # Phase 3: R > R_c -> Eq. (6a): f1(eta) = 2*eta^3 - 3*eta^2 + 1 - (R_c/R)^2 = 0
    # Strictly decreasing on [0, 1] from (1 - (R_c/R)^2) > 0 to -(R_c/R)^2 < 0
    c_rc = (r_c_um / r_um) ** 2
    lo, hi = 0.0, 1.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        val = 2.0 * mid**3 - 3.0 * mid**2 + 1.0 - c_rc
        if val > 0.0:
            lo = mid
        else:
            hi = mid
    eta = 0.5 * (lo + hi)

    # Eq. (6b): f2(phi) = phi^3 - (1 + 2*eta^3 - Q^2*(R_c/R)^2)*phi + 2*eta^3 = 0
    # At phi = eta: f2(eta) = eta*(eta^2 - 1 - 2*eta^3 + Q^2*c_rc + 2*eta^2)
    # Using 2*eta^3 = 3*eta^2 - 1 + c_rc -> f2(eta) = -eta*(1 - Q^2)*c_rc < 0
    # At phi = 1:   f2(1) = Q^2*c_rc > 0. Strictly convex on (0, 1) -> unique root in (eta, 1).
    coeff = 1.0 + 2.0 * eta**3 - (q_ratio**2) * c_rc
    lo_p, hi_p = eta, 1.0
    for _ in range(70):
        mid = 0.5 * (lo_p + hi_p)
        val = mid**3 - coeff * mid + 2.0 * eta**3
        if val < 0.0:
            lo_p = mid
        else:
            hi_p = mid
    phi = 0.5 * (lo_p + hi_p)
    return phi, eta


def simulate_greenspan_trajectory(
    params: GreenspanParams,
    r_init_um: float,
    t_init_day: float,
    eval_days: np.ndarray,
    dt_day: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate Browning (2021) Eq. (3) via RK4 and return ``(R, phi, eta)`` at ``eval_days``."""
    eval_days = np.asarray(eval_days, dtype=np.float64)
    if np.any(eval_days < t_init_day - 1e-12):
        raise ValueError("eval_days must be >= t_init_day")

    def rhs(r_val: float) -> float:
        r_safe = max(r_val, 1e-6)
        phi, eta = greenspan_structure(r_safe, params.q_ratio, params.r_c_um)
        return (params.s_per_day / 3.0) * (1.0 - phi**3 - params.gamma * eta**3) * r_safe

    r_out = np.empty_like(eval_days)
    phi_out = np.empty_like(eval_days)
    eta_out = np.empty_like(eval_days)

    r_cur = float(r_init_um)
    t_cur = float(t_init_day)
    for idx, t_target in enumerate(eval_days):
        t_tgt = float(t_target)
        while t_cur < t_tgt - 1e-12:
            h = min(dt_day, t_tgt - t_cur)
            k1 = rhs(r_cur)
            k2 = rhs(r_cur + 0.5 * h * k1)
            k3 = rhs(r_cur + 0.5 * h * k2)
            k4 = rhs(r_cur + h * k3)
            r_cur = max(1e-6, r_cur + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
            t_cur += h
        phi, eta = greenspan_structure(r_cur, params.q_ratio, params.r_c_um)
        r_out[idx] = r_cur
        phi_out[idx] = phi
        eta_out[idx] = eta
    return r_out, phi_out, eta_out


def fit_greenspan_building(
    building_summary: tuple[DaySummary, ...],
) -> tuple[GreenspanParams, dict[str, Any]]:
    """Fit the 4-parameter Greenspan ODE rival strictly on ``building_summary``."""
    days = np.array([float(s.day) for s in building_summary], dtype=np.float64)
    r_init = float(building_summary[0].mean_r_um)
    t_init = float(days[0])

    # Multi-start Nelder-Mead + L-BFGS-B in unconstrained log/logit space
    def unpack(theta: np.ndarray) -> GreenspanParams:
        s = float(np.exp(np.clip(theta[0], -4.0, 2.0)))
        q = float(0.05 + 0.90 / (1.0 + np.exp(-np.clip(theta[1], -10.0, 10.0))))
        r_c = float(np.exp(np.clip(theta[2], 3.5, 6.5)))
        gamma = float(np.exp(np.clip(theta[3], -4.0, 3.0)))
        return GreenspanParams(s_per_day=s, q_ratio=q, r_c_um=r_c, gamma=gamma)

    def obj(theta: np.ndarray) -> float:
        p = unpack(theta)
        r_hat, phi_hat, eta_hat = simulate_greenspan_trajectory(p, r_init, t_init, days)
        metrics = score_spheroid_rmse(r_hat, phi_hat, eta_hat, building_summary)
        return float(metrics["composite_nrmse"])

    starts = [
        np.array([np.log(0.45), 1.0, np.log(160.0), np.log(0.70)]),
        np.array([np.log(0.35), 1.5, np.log(220.0), np.log(0.50)]),
        np.array([np.log(0.60), 0.5, np.log(145.0), np.log(0.90)]),
        np.array([np.log(0.25), 2.0, np.log(245.0), np.log(0.65)]),
    ]
    best_res = None
    for x0 in starts:
        res1 = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-4, "fatol": 1e-5})
        res2 = minimize(obj, res1.x, method="Powell", options={"maxiter": 600, "ftol": 1e-6})
        cand = res2 if res2.fun <= res1.fun else res1
        if best_res is None or cand.fun < best_res.fun:
            best_res = cand

    assert best_res is not None
    best_params = unpack(best_res.x)
    r_hat, phi_hat, eta_hat = simulate_greenspan_trajectory(best_params, r_init, t_init, days)
    metrics = score_spheroid_rmse(r_hat, phi_hat, eta_hat, building_summary)
    return best_params, {
        "params": {
            "s_per_day": best_params.s_per_day,
            "q_ratio": best_params.q_ratio,
            "r_c_um": best_params.r_c_um,
            "gamma": best_params.gamma,
        },
        "building_metrics": metrics,
        "predictions": {
            "days": days.tolist(),
            "r_um": r_hat.tolist(),
            "phi": phi_hat.tolist(),
            "eta": eta_hat.tolist(),
        },
    }
