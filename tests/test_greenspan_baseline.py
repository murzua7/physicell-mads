"""Tests for the exact Greenspan (1972) / Browning (2021) Eqs. (3)-(6) continuum rival."""

from __future__ import annotations

import numpy as np
import pytest

from physicell_mads.browning_data import load_rmi_split, summarize_by_day
from physicell_mads.constants import BROWNING_TABLE1_WM983B
from physicell_mads.greenspan_baseline import (
    fit_greenspan_building,
    greenspan_structure,
    simulate_greenspan_trajectory,
)


def test_greenspan_structure_matches_browning_table1_and_refuses_bad_inputs() -> None:
    for ref in BROWNING_TABLE1_WM983B.values():
        phi, eta = greenspan_structure(ref["R_um"], ref["Q"], ref["R_c_um"])
        assert 0.0 <= eta <= phi < 1.0
        assert abs(phi - ref["phi"]) < 0.005
        assert abs(eta - ref["eta"]) < 0.005

    with pytest.raises(ValueError, match="finite and positive"):
        greenspan_structure(np.nan, 0.8, 150.0)
    with pytest.raises(ValueError, match="q_ratio"):
        greenspan_structure(300.0, 1.2, 150.0)


def test_greenspan_building_fit_reproduces_wm983b_growth() -> None:
    b_sum = summarize_by_day(load_rmi_split("building"))
    params, report = fit_greenspan_building(b_sum)
    assert params.s_per_day > 0.0
    assert 0.0 < params.q_ratio < 1.0
    assert report["building_metrics"]["composite_nrmse"] < 0.35

    r_hat, phi_hat, eta_hat = simulate_greenspan_trajectory(
        params,
        r_init_um=b_sum[0].mean_r_um,
        t_init_day=float(b_sum[0].day),
        eval_days=np.array([float(s.day) for s in b_sum]),
    )
    assert np.all(eta_hat <= phi_hat + 1e-12)
    assert r_hat[-1] > r_hat[0]
