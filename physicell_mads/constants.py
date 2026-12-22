"""Tier-1 verbatim physical constants and protocols from primary PhysiCell & Browning sources.

Every numerical literal below is quoted directly from published primary sources and
upstream PhysiCell/BioFVM reference code (with exact file and line citation). Zero biological
constants are invented or tuned here.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PhysiCellBiophysics:
    """Reference biophysical constants from Ghaffarizadeh (2018) & PhysiCell v1.14.2."""

    # Time scales (min) — ref-physicell/core/PhysiCell_constants.cpp:72-76
    diffusion_dt_min: float = 0.01
    mechanics_dt_min: float = 0.1
    phenotype_dt_min: float = 6.0

    # Microenvironment grid (micron) — BioFVM_microenvironment.cpp:1100-1102, 1172-1176
    dx_um: float = 20.0
    dy_um: float = 20.0
    dz_um: float = 20.0  # 2D slice z in [-10, 10] um -> voxel volume dV = 8000 um^3
    voxel_volume_um3: float = 8000.0
    mechanics_voxel_size_um: float = 30.0  # main-cancer_immune_3D.cpp:124

    # Oxygen transport — BioFVM_microenvironment.cpp:1164-1169; cancer_immune XML:130-137
    o2_diffusion_um2_per_min: float = 100000.0
    o2_decay_per_min: float = 0.1  # length scale sqrt(D/lam) = 1000 um
    o2_boundary_mmhg: float = 38.0  # 5% physioxic oxygen (Ghaffarizadeh 2018:510)
    o2_cancer_uptake_per_min: float = 10.0  # cancer_immune_2D.cpp:174
    o2_immune_relative_uptake: float = 0.1  # cancer_immune_2D.cpp:90 -> 1.0 /min
    o2_dead_relative_uptake: float = 0.1  # PhysiCell_cell.cpp:377 -> 0.10x uptake when dead

    # Oxygen phenotype thresholds (mmHg) — ref-physicell/core/PhysiCell_cell.cpp:109-124
    o2_hypoxic_threshold_mmhg: float = 15.0
    o2_hypoxic_response_mmhg: float = 8.0
    o2_hypoxic_saturation_mmhg: float = 4.0
    o2_necrosis_threshold_mmhg: float = 5.0
    o2_necrosis_max_mmhg: float = 2.5
    o2_proliferation_threshold_mmhg: float = 5.0
    o2_proliferation_saturation_default_mmhg: float = 160.0
    o2_proliferation_saturation_physioxic_mmhg: float = 38.0  # cancer_immune_2D.cpp:168
    max_necrosis_rate_per_min: float = 1.0 / (6.0 * 60.0)  # 6 h mean survival

    # Reference MCF-7 / MCF10A cell geometry & volume — PhysiCell_phenotype.cpp:550-633
    cell_volume_total_um3: float = 2494.0
    cell_fluid_fraction: float = 0.75
    cell_volume_nuclear_um3: float = 540.0
    cell_volume_cytoplasmic_um3: float = 1954.0
    cell_radius_um: float = 8.412710547954228  # (2494 / (4*pi/3))^(1/3)
    cell_nuclear_radius_um: float = 5.051670902881889
    cell_relative_rupture_volume: float = 2.0

    # Volume ODE rates (1/min) — PhysiCell_phenotype.cpp:585-591; standard_models.cpp:418-466
    fluid_change_rate_live_per_min: float = 3.0 / 60.0
    cytoplasmic_biomass_rate_live_per_min: float = 0.27 / 60.0
    nuclear_biomass_rate_live_per_min: float = 0.33 / 60.0
    fluid_change_rate_apop_per_min: float = 3.0 / 60.0
    cytoplasmic_biomass_rate_apop_per_min: float = 1.0 / 60.0
    nuclear_biomass_rate_apop_per_min: float = 0.35 / 60.0
    fluid_change_rate_nec_unlysed_per_min: float = 0.67 / 60.0
    fluid_change_rate_nec_lysed_per_min: float = 0.050 / 60.0
    cytoplasmic_biomass_rate_nec_per_min: float = 0.0032 / 60.0
    nuclear_biomass_rate_nec_per_min: float = 0.013 / 60.0

    # Live cycle & death reference rates (1/min) — PhysiCell_standard_models.cpp:290,445,487,767
    live_division_rate_per_min: float = 0.0432 / 60.0  # 0.00072 /min
    cancer_apoptosis_rate_pc4_per_min: float = 0.00319 / 60.0
    apoptosis_duration_min: float = 8.6 * 60.0  # 516.0 min
    necrosis_lysed_duration_min: float = 60.0 * 24.0 * 60.0  # 86400.0 min

    # Mechanics defaults (micron/min) — PhysiCell_phenotype.cpp:675-692
    cell_cell_adhesion_strength_um_per_min: float = 0.4
    cell_cell_repulsion_strength_um_per_min: float = 10.0
    relative_maximum_adhesion_distance: float = 1.25
    virtual_wall_repulsion_um_per_min: float = 100.0  # standard_models.cpp:692


@dataclass(frozen=True)
class CancerImmune2DDefaults:
    """Verbatim 2D cancer-immune protocol constants from Ozik (2019) & pc4cancerimmune v1.6.0."""

    # Domain & protocol — pc4cancerimmune/data/PhysiCell_settings.xml:77-90,155-218
    x_min_um: float = -750.0
    x_max_um: float = 750.0
    y_min_um: float = -750.0
    y_max_um: float = 750.0
    nx: int = 75  # 1500 / 20
    ny: int = 75
    initial_tumour_radius_um: float = 250.0
    initial_tumour_count_2d_exact: int = 889  # exact hex-pack circle at R=250, r=8.4127
    initial_tumour_count_2d_stated: int = 900  # Ozik 2019:428
    immune_activation_time_min: float = 20160.0  # 14 days
    max_time_min: float = 30240.0  # 21 days
    immune_bolus_count_2d: int = 125  # Ozik 2019:385; XML:158
    immune_seeding_min_dist_um: float = 30.0  # XML:160
    immune_seeding_thickness_um: float = 75.0  # XML:162

    # Immunostimulatory factor — pc4cancerimmune/data/PhysiCell_settings.xml:127-134
    chemokine_diffusion_um2_per_min: float = 1000.0
    chemokine_decay_per_min: float = 0.016  # length scale sqrt(1000/0.016) = 250 um
    chemokine_secretion_rate_per_min: float = 10.0  # cancer_immune_2D.cpp:178,528,537
    chemokine_saturation_density: float = 1.0

    # Oncoprotein & attachment — pc4cancerimmune/data/PhysiCell_settings.xml:168-218
    oncoprotein_mean: float = 1.0
    oncoprotein_sd: float = 0.25
    oncoprotein_saturation: float = 2.0
    oncoprotein_threshold_default: float = 0.5  # config.xml:189; REF XML:292
    min_attachment_distance_um: float = 14.0
    max_attachment_distance_um: float = 18.0
    elastic_coefficient_per_min: float = 0.01
    immune_migration_speed_um_per_min: float = 1.0
    immune_persistence_time_min: float = 10.0
    immune_migration_bias_default: float = 0.5
    immune_relative_adhesion: float = 0.0
    immune_relative_repulsion: float = 5.0  # -> 50.0 um/min
    immune_apoptosis_rate_default_per_min: float = 6.944e-5  # 10-day mean survival
    immune_attachment_rate_default_per_min: float = 0.2
    immune_attachment_lifetime_default_min: float = 60.0
    immune_kill_rate_default_per_min: float = 1.0 / 15.0  # 0.06667 /min


# Ozik et al. (2019) Table 2 exact 6D design hypercube (ozik-2019-immune-tumour.md:335-365)
OZIK_2019_DESIGN_BOUNDS: dict[str, tuple[float, float]] = {
    "immune_apoptosis_rate": (6.94e-6, 6.94e-4),  # d1 [1/min]
    "oncoprotein_threshold": (0.1, 1.0),  # d2 [dimensionless]
    "immune_kill_rate": (0.1, 1.0),  # d3 [1/min]
    "immune_attachment_rate": (0.01, 1.0),  # d4 [1/min]
    "immune_attachment_lifetime": (10.0, 90.0),  # d5 [min]
    "immune_migration_bias": (0.1, 0.9),  # d6 [dimensionless]
}

# Browning et al. (2021) Table 1 limiting structure for WM983b (browning-2021-spheroids.md:419-496)
BROWNING_TABLE1_WM983B: dict[int, dict[str, float]] = {
    2500: {"day": 21.0, "R_um": 340.0, "phi": 0.899, "eta": 0.719, "Q": 0.750, "R_c_um": 149.0, "gamma": 0.737},
    5000: {"day": 18.0, "R_um": 353.0, "phi": 0.895, "eta": 0.716, "Q": 0.758, "R_c_um": 156.0, "gamma": 0.768},
    10000: {"day": 18.0, "R_um": 356.0, "phi": 0.901, "eta": 0.742, "Q": 0.771, "R_c_um": 145.0, "gamma": 0.657},
}

PHYSICELL_BIOPHYSICS = PhysiCellBiophysics()
CANCER_IMMUNE_2D_DEFAULTS = CancerImmune2DDefaults()
