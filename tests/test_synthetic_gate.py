"""Tests for the RMI synthetic outside-menu two-species recovery gate."""

from __future__ import annotations

import numpy as np

from physicell_mads.spheroid_2d import Spheroid2DConfig
from physicell_mads.synthetic_gate import simulate_outside_menu_two_species_truth


def test_outside_menu_two_species_truth_generates_three_layer_spheroid() -> None:
    cfg = Spheroid2DConfig(nx=25, ny=25, n_base=32, dt_macro_min=180.0, n_biofvm_substeps=4, n_mech_substeps=2)
    r, phi, eta = simulate_outside_menu_two_species_truth(cfg, r_init_um=183.0, total_days=4.0)
    assert np.all(np.isfinite(r)) and np.all(np.isfinite(phi)) and np.all(np.isfinite(eta))
    assert np.all(r > 0.0)
    assert np.all(eta >= 0.0)
    assert np.all(phi >= eta - 1e-12)
    assert np.all(phi < 1.0)
    assert r[-1] > r[0]
