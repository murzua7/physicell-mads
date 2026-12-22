"""Differentiable 2D PhysiCell multicellular and tumour-immune simulator atop mads-jax."""

from __future__ import annotations

from physicell_mads.constants import (
    BROWNING_TABLE1_WM983B,
    CANCER_IMMUNE_2D_DEFAULTS,
    OZIK_2019_DESIGN_BOUNDS,
    PHYSICELL_BIOPHYSICS,
)

__version__ = "0.1.0.dev0"

__all__ = [
    "BROWNING_TABLE1_WM983B",
    "CANCER_IMMUNE_2D_DEFAULTS",
    "OZIK_2019_DESIGN_BOUNDS",
    "PHYSICELL_BIOPHYSICS",
    "__version__",
]
