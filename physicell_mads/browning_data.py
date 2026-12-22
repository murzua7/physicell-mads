"""Browning et al. (2021) confocal melanoma spheroid loader, Greenspan baseline, and RMI split.

Primary source: ``data/browning2021_confocal_spheroids.csv`` (994 spheroids; CC-BY-4.0,
*eLife* 2021;10:e73020, PMCID PMC8741212).

Observables (verbatim from Browning 2021 lines 224, 246, 272):
- ``R`` [um]: equivalent circular outer radius ``sqrt(Area / pi)`` from confocal equatorial slice.
- ``phi`` [dimensionless]: linear relative inhibited-core radius ``R_i / R`` (NOT area fraction).
- ``eta`` [dimensionless]: linear relative necrotic-core radius ``R_n / R`` (NOT area fraction).
- Constitutive ordering invariant: ``0 <= eta <= phi < 1``.
"""

from __future__ import annotations

import csv
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_BROWNING_CSV = Path(
    os.environ.get(
        "PHYSICELL_BROWNING_CSV",
        str(Path(__file__).resolve().parents[1] / "data" / "browning2021_confocal_spheroids.csv"),
    )
)


@dataclass(frozen=True)
class SpheroidRecord:
    """One fixed confocal melanoma spheroid observation from Browning et al. (2021)."""

    cell_line: str  # "983b" or "793b"
    initial_cells_3d: int  # 2500, 5000, or 10000
    day: int
    r_um: float
    phi: float
    eta: float


@dataclass(frozen=True)
class DaySummary:
    """Empirical summary statistics for one (CellLine, InitialCondition, Day) cohort."""

    cell_line: str
    initial_cells_3d: int
    day: int
    n: int
    mean_r_um: float
    mean_phi: float
    mean_eta: float
    std_r_um: float
    std_phi: float
    std_eta: float


def file_sha256(path: Path = DEFAULT_BROWNING_CSV) -> str:
    """Compute SHA-256 hex digest of the local Browning (2021) raw CSV."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_all_browning_records(path: Path = DEFAULT_BROWNING_CSV) -> tuple[SpheroidRecord, ...]:
    """Load and validate all 994 Browning (2021) confocal spheroid records."""
    records: list[SpheroidRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            r_val = float(row["R"])
            phi_val = float(row["ϕ"])
            eta_val = float(row["η"])
            if not (np.isfinite(r_val) and np.isfinite(phi_val) and np.isfinite(eta_val)):
                raise ValueError(f"Non-finite measurement in Browning CSV: {row}")
            if r_val <= 0.0 or not (0.0 <= eta_val <= phi_val < 1.0):
                raise ValueError(f"Ordering/positivity invariant violated in CSV: {row}")
            records.append(
                SpheroidRecord(
                    cell_line=row["CellLine"].strip(),
                    initial_cells_3d=int(row["InitialCondition"]),
                    day=int(row["Day"]),
                    r_um=r_val,
                    phi=phi_val,
                    eta=eta_val,
                )
            )
    return tuple(records)


def load_rmi_split(
    split: str,
    *,
    path: Path = DEFAULT_BROWNING_CSV,
    allow_locked_freeze: bool = False,
) -> tuple[SpheroidRecord, ...]:
    """Return strictly disjoint Building, Checking, or Locked cohorts under our RMI protocol.

    Splits:
    - ``"building"``: WM983b, IC=5000, Days 4..18 (n=119; spans Phases 1, 2, and 3 to steady state).
    - ``"checking"``: WM983b, IC=2500, Days 4..21 (n=145; downward 2x seeding extrapolation).
    - ``"checking_phase4_diag"``: WM983b, IC=5000, Day 21 (n=31; unmodelled Phase 4 decay check).
    - ``"locked_wm983b_10k"``: WM983b, IC=10000, Days 3..21 (n=146; zero-refit upward 2x holdout).
    - ``"locked_wm793b"``: All WM793b cohorts (n=538; cross-cell-line nested freeze transfer).
    """
    if split.startswith("locked_") and not allow_locked_freeze:
        raise PermissionError(
            f"Refusing to open locked split {split!r}: set allow_locked_freeze=True only at freeze."
        )
    all_rows = load_all_browning_records(path)
    if split == "building":
        return tuple(
            r for r in all_rows if r.cell_line == "983b" and r.initial_cells_3d == 5000 and 4 <= r.day <= 18
        )
    if split == "checking":
        return tuple(
            r for r in all_rows if r.cell_line == "983b" and r.initial_cells_3d == 2500 and 4 <= r.day <= 21
        )
    if split == "checking_phase4_diag":
        return tuple(
            r for r in all_rows if r.cell_line == "983b" and r.initial_cells_3d == 5000 and r.day == 21
        )
    if split == "locked_wm983b_10k":
        return tuple(r for r in all_rows if r.cell_line == "983b" and r.initial_cells_3d == 10000)
    if split == "locked_wm793b":
        return tuple(r for r in all_rows if r.cell_line == "793b")
    raise ValueError(f"Unknown RMI split: {split!r}")


def summarize_by_day(records: tuple[SpheroidRecord, ...]) -> tuple[DaySummary, ...]:
    """Aggregate records into per-(cell_line, initial_cells_3d, day) mean/std cohorts."""
    groups: dict[tuple[str, int, int], list[SpheroidRecord]] = {}
    for rec in records:
        groups.setdefault((rec.cell_line, rec.initial_cells_3d, rec.day), []).append(rec)
    out: list[DaySummary] = []
    for key in sorted(groups):
        cl, ic, day = key
        grp = groups[key]
        rs = np.array([g.r_um for g in grp], dtype=np.float64)
        phis = np.array([g.phi for g in grp], dtype=np.float64)
        etas = np.array([g.eta for g in grp], dtype=np.float64)
        out.append(
            DaySummary(
                cell_line=cl,
                initial_cells_3d=ic,
                day=day,
                n=len(grp),
                mean_r_um=float(np.mean(rs)),
                mean_phi=float(np.mean(phis)),
                mean_eta=float(np.mean(etas)),
                std_r_um=float(np.std(rs, ddof=1)) if len(grp) > 1 else 0.0,
                std_phi=float(np.std(phis, ddof=1)) if len(grp) > 1 else 0.0,
                std_eta=float(np.std(etas, ddof=1)) if len(grp) > 1 else 0.0,
            )
        )
    return tuple(out)


def invert_greenspan_steady_state(r_um: float, phi: float, eta: float) -> tuple[float, float, float]:
    """Invert Browning (2021) Eqs. (6)-(7) from steady-state ``(R, phi, eta)`` to ``(Q, R_c, gamma)``.

    Verifies exact internal consistency with Table 1 (browning-2021-spheroids.md:419-496):
    - ``R_c^2 = R^2 * (1 - 3*eta^2 + 2*eta^3)``
    - ``Q^2 * R_c^2 = R^2 * (1 + 2*eta^3 - phi^2 - 2*eta^3 / phi)``
    - ``gamma = (1 - phi^3) / eta^3``
    """
    vals = np.array([r_um, phi, eta], dtype=np.float64)
    if not np.all(np.isfinite(vals)):
        raise ValueError("Non-finite input to invert_greenspan_steady_state")
    if r_um <= 0.0 or not (0.0 < eta <= phi < 1.0):
        raise ValueError(f"Expected R > 0 and 0 < eta <= phi < 1, got {(r_um, phi, eta)}")

    r_c_sq = (r_um * r_um) * (1.0 - 3.0 * eta * eta + 2.0 * eta * eta * eta)
    if r_c_sq <= 0.0:
        raise ValueError(f"Non-positive R_c^2={r_c_sq}")
    r_c = float(np.sqrt(r_c_sq))
    q_sq = ((r_um * r_um) * (1.0 + 2.0 * eta**3 - phi**2 - 2.0 * eta**3 / phi)) / r_c_sq
    if q_sq <= 0.0:
        raise ValueError(f"Non-positive Q^2={q_sq}")
    q = float(np.sqrt(q_sq))
    gamma = float((1.0 - phi**3) / (eta**3))
    return q, r_c, gamma


def score_spheroid_rmse(
    pred_r_um: np.ndarray,
    pred_phi: np.ndarray,
    pred_eta: np.ndarray,
    summaries: tuple[DaySummary, ...],
) -> dict[str, float]:
    """Compute standardized & physical-unit RMSE across day summaries; refuses any NaN/Inf."""
    p_r = np.asarray(pred_r_um, dtype=np.float64)
    p_phi = np.asarray(pred_phi, dtype=np.float64)
    p_eta = np.asarray(pred_eta, dtype=np.float64)
    for name, arr in (("pred_r_um", p_r), ("pred_phi", p_phi), ("pred_eta", p_eta)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values")
    if not (len(p_r) == len(p_phi) == len(p_eta) == len(summaries)):
        raise ValueError("Prediction lengths must match number of day summaries")
    if np.any(p_r <= 0.0) or np.any(p_eta < 0.0) or np.any(p_phi >= 1.0) or np.any(p_eta > p_phi + 1e-12):
        raise ValueError("Predicted (R, phi, eta) violates constitutive ordering 0 <= eta <= phi < 1")

    obs_r = np.array([s.mean_r_um for s in summaries], dtype=np.float64)
    obs_phi = np.array([s.mean_phi for s in summaries], dtype=np.float64)
    obs_eta = np.array([s.mean_eta for s in summaries], dtype=np.float64)

    rmse_r = float(np.sqrt(np.mean((p_r - obs_r) ** 2)))
    rmse_phi = float(np.sqrt(np.mean((p_phi - obs_phi) ** 2)))
    rmse_eta = float(np.sqrt(np.mean((p_eta - obs_eta) ** 2)))
    # Combined dimensionless error scaling R by 350 um (WM983b steady-state scale)
    composite = float(np.sqrt(((rmse_r / 350.0) ** 2 + rmse_phi**2 + rmse_eta**2) / 3.0))
    return {
        "rmse_r_um": rmse_r,
        "rmse_phi": rmse_phi,
        "rmse_eta": rmse_eta,
        "composite_nrmse": composite,
    }
