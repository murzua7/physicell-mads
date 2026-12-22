"""Tests for the C++ MathCancer/PhysiCell parity verifier (including NaN & drift refusal)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from physicell_mads.parity import verify_cpp_parity


def test_verify_cpp_parity_live_or_refusal(tmp_path: Path) -> None:
    live_json = os.environ.get("PHYSICELL_CPP_PARITY_JSON")
    if live_json and Path(live_json).is_file():
        report = verify_cpp_parity(live_json)
        assert report["passed"] is True
        # Planted drift mutation MUST fail loudly
        corrupted = json.loads(Path(live_json).read_text(encoding="utf-8"))
        corrupted["biofvm_2d"]["oxygen"][7][7] += 1e-4
        bad_path = tmp_path / "drift.json"
        bad_path.write_text(json.dumps(corrupted), encoding="utf-8")
        with pytest.raises(AssertionError, match="parity failed"):
            verify_cpp_parity(bad_path)

        # Planted NaN MUST fail loudly
        corrupted["biofvm_2d"]["oxygen"][7][7] = float("nan")
        nan_path = tmp_path / "nan.json"
        nan_path.write_text(json.dumps(corrupted), encoding="utf-8")
        with pytest.raises(ValueError, match="NaN or Inf"):
            verify_cpp_parity(nan_path)
    else:
        # Minimal synthetic refusal test when C++ binary artifact is not mounted locally
        dummy = {
            "physicell_version": "test",
            "biofvm_version": "test",
            "biofvm_2d": {
                "nx": 15,
                "ny": 15,
                "dx": 20.0,
                "x_min": -150.0,
                "y_min": -150.0,
                "dt": 0.01,
                "steps": 1,
                "voxel_volume": 8000.0,
                "oxygen": [[float("nan")] * 15 for _ in range(15)],
                "chemokine": [[0.0] * 15 for _ in range(15)],
                "grad_oxygen_x": [[0.0] * 15 for _ in range(15)],
                "grad_oxygen_y": [[0.0] * 15 for _ in range(15)],
                "grad_chemokine_x": [[0.0] * 15 for _ in range(15)],
                "grad_chemokine_y": [[0.0] * 15 for _ in range(15)],
            },
            "mechanics_2d": {
                "n_cells": 2,
                "dt": 0.1,
                "steps": 1,
                "init_pos": [[0.0, 0.0], [10.0, 0.0]],
                "init_radii": [8.4, 8.4],
                "init_c_rep": [10.0, 10.0],
                "init_c_adh": [0.4, 0.4],
                "final_pos": [[0.0, 0.0], [10.0, 0.0]],
                "final_prev_vel": [[0.0, 0.0], [0.0, 0.0]],
                "final_pressure": [0.0, 0.0],
            },
        }
        nan_path = tmp_path / "nan.json"
        nan_path.write_text(json.dumps(dummy), encoding="utf-8")
        with pytest.raises(ValueError, match="NaN or Inf"):
            verify_cpp_parity(nan_path)
