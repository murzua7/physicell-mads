"""Canonical four-tier mads-jax ontology for 2D PhysiCell Cancer-Immune MADS.

Separates every structural element strictly by epistemic tier (ontological-tiering-ethos.md):
- Tier 0 (Rank 1): Exact finite-volume oxygen & chemokine mass conservation, exact tumour and
  immune cell-lineage mass conservation, non-negative densities, radial ordering 0 <= eta <= phi < 1,
  and 2D pairwise action-reaction symmetry.
- Tier 1 (Rank 2): Verbatim dated biophysical constants and experimental protocols from
  Ghaffarizadeh et al. (2018), Ozik et al. (2018, 2019), PhysiCell v1.14.2, and pc4cancerimmune v1.6.0.
- Tier 2 (Rank 3): Replicated empirical validation targets from Browning et al. (2021) Table 1
  (994 confocal melanoma spheroids) and Ozik et al. (2019) 6D cancer-immune design benchmarks.
- Tier 3 (Rank 3-4): Swappable PhysiCell behavioural closures (oxygen-and-oncoprotein proliferation,
  hypoxic necrosis, pairwise repulsion-adhesion mechanics, biased persistent chemotaxis, and
  contact-mediated immune attachment/killing) parameterized cleanly for gradient calibration.
"""

from __future__ import annotations

from pathlib import Path

from mads_jax.ontology import Ontology
from mads_jax.ontology.io import to_toml

from physicell_mads.constants import (
    BROWNING_TABLE1_WM983B,
    CANCER_IMMUNE_2D_DEFAULTS,
    PHYSICELL_BIOPHYSICS,
)


def build_physicell_2d_ontology(
    nx: int = 15,
    ny: int = 15,
    n_tumour: int = 48,
    n_immune: int = 12,
) -> Ontology:
    """Build and return the four-tier 2D PhysiCell Cancer-Immune MADS ontology.

    Default capacities (15x15 grid, 48 tumour, 12 immune) support sub-second local audit and
    unit verification; pass ``nx=75, ny=75, n_tumour=2048, n_immune=125`` for full Ozik (2019)
    2D production scale (1500 x 1500 um domain, 889 initial tumour cells, 125 immune bolus).
    """
    n_voxels = nx * ny
    # 4-neighbor interior horizontal + vertical directed diffusion edges (2 per interior bond)
    cap_diffusion = 2 * ((nx - 1) * ny + nx * (ny - 1))
    # Each tumour cell couples to up to 4 bilinearly adjacent voxels
    cap_tumour_voxel = 4 * n_tumour
    # Each immune cell couples to up to 4 bilinearly adjacent voxels for O2 uptake & chemokine grad
    cap_immune_voxel = 4 * n_immune
    # Immune-tumour interaction graph: up to min(n_tumour, 8) candidate targets per immune cell
    cap_immune_tumour = n_immune * min(n_tumour, 8)

    o = Ontology("physicell-2d-cancer-immune-mads")

    # ------------------------------------------------------------------ Agent types (C1)
    o.agent_type(
        "voxels",
        capacity=n_voxels,
        count_rule=(
            f"2D BioFVM uniform finite-volume grid ({nx} x {ny} = {n_voxels} voxels, "
            "dx=dy=dz=20 um, dV=8000 um^3; Ghaffarizadeh 2018 & pc4cancerimmune XML:77-86)"
        ),
        description="Finite-volume microenvironment voxels holding diffusing oxygen and chemokine.",
    )
    o.agent_type(
        "tumour_cells",
        capacity=n_tumour,
        count_rule=(
            f"Fixed-capacity padded 2D off-lattice tumour cell buffer (capacity={n_tumour}; "
            "889 exact hex-packed opening cells at R=250 um in full Ozik 2019 2D protocol)"
        ),
        description="Heterogeneous individual tumour cells carrying oncoprotein p and 2D coordinates.",
    )
    o.agent_type(
        "immune_cells",
        capacity=n_immune,
        count_rule=(
            f"Fixed-capacity 2D cytotoxic effector immune cell population (capacity={n_immune}; "
            "125 immune cells introduced in bolus ring at t=14 days in Ozik 2019:385)"
        ),
        description="Motile non-proliferating cytotoxic immune cells performing chemotaxis and killing.",
    )

    # ------------------------------------------------------------------ Quantities
    # Voxels: conserved substrate masses + boundary/decay/source counter-ledgers + gradients
    o.quantity("voxels", "o2_mass", "stock", unit="mmHg*um^3")
    o.quantity("voxels", "o2_reservoir", "stock", unit="mmHg*um^3")
    o.quantity("voxels", "chem_mass", "stock", unit="dimless*um^3")
    o.quantity("voxels", "chem_reservoir", "stock", unit="dimless*um^3")
    o.quantity("voxels", "chem_grad_x", "signal", unit="1/um")
    o.quantity("voxels", "chem_grad_y", "signal", unit="1/um")
    o.quantity("voxels", "x_center", "const", unit="um")
    o.quantity("voxels", "y_center", "const", unit="um")
    o.quantity("voxels", "is_dirichlet", "const", unit="indicator 0/1")

    # Tumour cells: conserved cell-lineage mass pools + oxygen intake + 2D kinematics
    o.quantity("tumour_cells", "live_prolif", "stock", unit="cell-equiv")
    o.quantity("tumour_cells", "live_quiescent", "stock", unit="cell-equiv")
    o.quantity("tumour_cells", "apoptotic", "stock", unit="cell-equiv")
    o.quantity("tumour_cells", "necrotic", "stock", unit="cell-equiv")
    o.quantity("tumour_cells", "cleared", "stock", unit="cell-equiv")
    o.quantity("tumour_cells", "birth_pool", "stock", unit="cell-equiv")
    o.quantity("tumour_cells", "o2_taken", "stock", unit="mmHg*um^3")
    o.quantity("tumour_cells", "pos_x", "signal", unit="um")
    o.quantity("tumour_cells", "pos_y", "signal", unit="um")
    o.quantity("tumour_cells", "vel_x", "signal", unit="um/min")
    o.quantity("tumour_cells", "vel_y", "signal", unit="um/min")
    o.quantity("tumour_cells", "radius", "signal", unit="um")
    o.quantity("tumour_cells", "local_o2", "signal", unit="mmHg")
    o.quantity("tumour_cells", "oncoprotein", "const", unit="dimensionless p >= 0")

    # Immune cells: conserved lineage pools + oxygen intake + 2D kinematics & motility
    o.quantity("immune_cells", "alive_free", "stock", unit="cell-equiv")
    o.quantity("immune_cells", "alive_docked", "stock", unit="cell-equiv")
    o.quantity("immune_cells", "apoptotic", "stock", unit="cell-equiv")
    o.quantity("immune_cells", "cleared", "stock", unit="cell-equiv")
    o.quantity("immune_cells", "o2_taken", "stock", unit="mmHg*um^3")
    o.quantity("immune_cells", "pos_x", "signal", unit="um")
    o.quantity("immune_cells", "pos_y", "signal", unit="um")
    o.quantity("immune_cells", "vel_x", "signal", unit="um/min")
    o.quantity("immune_cells", "vel_y", "signal", unit="um/min")
    o.quantity("immune_cells", "mot_x", "signal", unit="um/min")
    o.quantity("immune_cells", "mot_y", "signal", unit="um/min")
    o.quantity("immune_cells", "local_o2", "signal", unit="mmHg")

    # ------------------------------------------------------------------ Stored relations (C2)
    o.relation(
        "voxel_diffusion",
        "voxels",
        "voxels",
        capacity=cap_diffusion,
        weights="observed",
        description="2D 4-neighbor finite-volume stencil connecting adjacent BioFVM voxels.",
    )
    o.relation(
        "tumour_voxel_link",
        "tumour_cells",
        "voxels",
        capacity=cap_tumour_voxel,
        weights="observed",
        description="Spatial cell-to-voxel coupling for tumour oxygen uptake and chemokine secretion.",
    )
    o.relation(
        "immune_voxel_link",
        "immune_cells",
        "voxels",
        capacity=cap_immune_voxel,
        weights="observed",
        description="Spatial immune-to-voxel coupling for 0.1x oxygen uptake and local chemokine gradient.",
    )
    o.relation(
        "immune_tumour_contact",
        "immune_cells",
        "tumour_cells",
        capacity=cap_immune_tumour,
        weights="observed",
        description="Symmetric proximity and docking contact graph between immune and tumour cells.",
    )

    # ------------------------------------------------------------------ Tier 0: Conservation & Invariants
    o.conserved(
        "oxygen_mass",
        members=("voxels.o2_mass", "voxels.o2_reservoir", "tumour_cells.o2_taken", "immune_cells.o2_taken"),
        credential="rank 1: constitutive finite-volume oxygen mass balance (BioFVM_basic_agent.cpp:324-345)",
        generative_process=(
            "Every unit of dissolved oxygen inside the 2D BioFVM domain either diffuses between adjacent "
            "voxels with exact opposite flux legs, enters or leaves through the outer Dirichlet boundary "
            "and decay reservoir, or is internalized by active tumour and immune cells."
        ),
        consequences=(
            "Prevents spurious creation or disappearance of dissolved oxygen across time steps or parameter "
            "updates. Any violation indicates a coding defect in diffusion or cellular uptake."
        ),
        convention="Discrete finite-volume double-entry balance in mmHg * um^3 (dV = 8000 um^3).",
    )
    o.conserved(
        "chemokine_mass",
        members=("voxels.chem_mass", "voxels.chem_reservoir"),
        credential="rank 1: constitutive finite-volume chemokine balance (BioFVM_solvers.cpp:327-355)",
        generative_process=(
            "Immunostimulatory chemokine diffuses across zero-flux Neumann boundaries between adjacent "
            "voxels with zero-sum flux legs, while cancer secretion and natural decay reconcile against "
            "the explicit voxel chemokine reservoir stock."
        ),
        consequences=(
            "Guarantees exact conservation of immunostimulatory factor across zero-flux boundaries so "
            "chemotaxis gradients reflect only declared tumour secretion and decay."
        ),
        convention="Discrete finite-volume zero-flux Neumann balance in dimensionless * um^3.",
    )
    o.conserved(
        "tumour_cell_lineage",
        members=(
            "tumour_cells.live_prolif",
            "tumour_cells.live_quiescent",
            "tumour_cells.apoptotic",
            "tumour_cells.necrotic",
            "tumour_cells.cleared",
            "tumour_cells.birth_pool",
        ),
        credential="rank 1: constitutive cell-state partition & lineage conservation (Ghaffarizadeh 2018)",
        generative_process=(
            "Every tumour cell slot partitions its lineage weight across mutually exclusive physiological "
            "states (proliferating, quiescent, apoptotic, necrotic, cleared) plus its unspent division "
            "capacity pool so mitosis, arrest, death, and clearance conserve total slot weight identically."
        ),
        consequences=(
            "Eliminates double-counted deaths and unrecorded cell creation under simultaneous hypoxia, "
            "apoptosis, and immune killing hazards."
        ),
        convention="Double-entry lineage accounting per fixed-capacity cell slot in cell-equivalents.",
    )
    o.conserved(
        "immune_cell_lineage",
        members=(
            "immune_cells.alive_free",
            "immune_cells.alive_docked",
            "immune_cells.apoptotic",
            "immune_cells.cleared",
        ),
        credential="rank 1: constitutive immune population conservation (Ozik 2019:385; non-proliferating)",
        generative_process=(
            "Immune effector cells in pc4cancerimmune are non-proliferating and transition strictly among "
            "free searching, docked attacking, apoptotic dying, and cleared states with zero spontaneous "
            "creation after the bolus arrival."
        ),
        consequences=(
            "Guarantees exact immune population conservation across docking, detaching, and background "
            "immune apoptosis transitions."
        ),
        convention="Closed non-proliferating immune lineage balance in cell-equivalents.",
    )

    o.invariant(
        "nonnegative_substrate_masses",
        reads=("voxels.o2_mass", "voxels.chem_mass"),
        credential="rank 1: physical non-negativity of concentrations (M-matrix BioFVM solver)",
        kind="bounds",
        expression="voxels.o2_mass >= 0 and voxels.chem_mass >= 0",
        generative_process=(
            "Oxygen partial pressure and immunostimulatory factor density are physical concentrations "
            "that can never fall below zero under implicit diffusion, decay, and backward-Euler uptake."
        ),
        consequences=(
            "Prevents unphysical negative concentrations from flipping proliferation or chemotaxis signs."
        ),
    )
    o.invariant(
        "radial_shell_ordering",
        reads=("tumour_cells.live_prolif", "tumour_cells.live_quiescent", "tumour_cells.necrotic"),
        credential="rank 1: geometric nesting of spheroid layers 0 <= eta <= phi < 1 (Browning 2021:272)",
        kind="bounds",
        expression="0 <= necrotic_radius_ratio <= inhibited_radius_ratio < 1",
        generative_process=(
            "Because dead necrotic cells are a subset of non-proliferating cells inside the spheroid, "
            "the relative necrotic core radius eta can never exceed the relative inhibited radius phi."
        ),
        consequences=(
            "Ensures observable mappings match Browning et al. (2021) Eq. (3) and Table 1 definitions."
        ),
    )

    # ------------------------------------------------------------------ Tier 1: Verbatim Constants
    bp = PHYSICELL_BIOPHYSICS
    ci = CANCER_IMMUNE_2D_DEFAULTS
    o.institution(
        "o2_diffusion_coeff",
        credential="rank 2: Ghaffarizadeh et al. (2018) & BioFVM_microenvironment.cpp:1164",
        start="2018-02-23",
        regime="physicell_v1_physioxia",
        kind="measured_constant",
        value=bp.o2_diffusion_um2_per_min,
        uncertainty_low=80000.0,
        uncertainty_high=120000.0,
        unit="um^2/min",
        description="Oxygen diffusion coefficient D_O2 = 100,000 um^2/min in tissue (+/-20% tissue range).",
    )
    o.institution(
        "o2_decay_rate",
        credential="rank 2: Ghaffarizadeh et al. (2018) & cancer_immune XML:131",
        start="2018-02-23",
        regime="physicell_v1_physioxia",
        kind="measured_constant",
        value=bp.o2_decay_per_min,
        uncertainty_low=0.05,
        uncertainty_high=0.20,
        unit="1/min",
        description="Background oxygen decay rate lambda_O2 = 0.1 /min (length scale 1000 um).",
    )
    o.institution(
        "o2_boundary_physioxia",
        credential="rank 2: Ghaffarizadeh et al. (2018:510) & cancer_immune XML:135",
        start="2018-02-23",
        regime="physicell_v1_physioxia",
        kind="dated_input",
        value=bp.o2_boundary_mmhg,
        unit="mmHg",
        description="Outer Dirichlet boundary oxygen tension pO2 = 38.0 mmHg (5% physioxia).",
    )
    o.institution(
        "chemokine_diffusion_coeff",
        credential="rank 2: Ozik et al. (2019) & pc4cancerimmune XML:128",
        start="2019-04-01",
        regime="ozik_2019_2d_cancer_immune",
        kind="measured_constant",
        value=ci.chemokine_diffusion_um2_per_min,
        uncertainty_low=500.0,
        uncertainty_high=2000.0,
        unit="um^2/min",
        description="Immunostimulatory factor diffusion coefficient D = 1000 um^2/min.",
    )
    o.institution(
        "chemokine_decay_rate",
        credential="rank 2: Ozik et al. (2019) & pc4cancerimmune XML:129",
        start="2019-04-01",
        regime="ozik_2019_2d_cancer_immune",
        kind="measured_constant",
        value=ci.chemokine_decay_per_min,
        uncertainty_low=0.008,
        uncertainty_high=0.032,
        unit="1/min",
        description="Immunostimulatory factor decay rate lambda = 0.016 /min (length scale 250 um).",
    )
    o.institution(
        "o2_prolif_threshold",
        credential="rank 2: PhysiCell_cell.cpp:116 & cancer_immune_2D.cpp:168",
        start="2018-02-23",
        regime="physicell_v1_physioxia",
        kind="measured_constant",
        value=bp.o2_proliferation_threshold_mmhg,
        uncertainty_low=2.5,
        uncertainty_high=10.0,
        unit="mmHg",
        description="Hypoxic proliferation arrest threshold pO2 = 5.0 mmHg.",
    )
    o.institution(
        "o2_necrosis_threshold",
        credential="rank 2: PhysiCell_cell.cpp:113",
        start="2018-02-23",
        regime="physicell_v1_physioxia",
        kind="measured_constant",
        value=bp.o2_necrosis_threshold_mmhg,
        uncertainty_low=2.5,
        uncertainty_high=8.0,
        unit="mmHg",
        description="Hypoxic necrosis onset threshold pO2 = 5.0 mmHg (max rate at 2.5 mmHg).",
    )
    o.institution(
        "mcf7_cell_radius",
        credential="rank 2: PhysiCell_phenotype.cpp:627 (V = 2494 um^3); Browning 2021:519 (11.7-17.5 um dia)",
        start="2018-02-23",
        regime="physicell_v1_physioxia",
        kind="measured_constant",
        value=bp.cell_radius_um,
        uncertainty_low=5.8,
        uncertainty_high=9.5,
        unit="um",
        description="Reference spherical tumour cell radius R = 8.4127 um.",
    )
    o.institution(
        "apoptosis_duration_const",
        credential="rank 2: PhysiCell_standard_models.cpp:445 (8.6 h)",
        start="2018-02-23",
        regime="physicell_v1_physioxia",
        kind="measured_constant",
        value=bp.apoptosis_duration_min,
        uncertainty_low=360.0,
        uncertainty_high=720.0,
        unit="min",
        description="Fixed apoptosis clearance duration T_apop = 516.0 min (8.6 hours).",
    )
    o.institution(
        "immune_bolus_protocol",
        credential="rank 2: Ozik et al. (2019:385) & pc4cancerimmune XML:155,158",
        start="2019-04-01",
        regime="ozik_2019_2d_cancer_immune",
        kind="enacted_rule",
        value=ci.immune_activation_time_min,
        unit="min",
        description="Protocol bolus introduction of 125 immune cells at t = 20160 min (14 days).",
    )

    # ------------------------------------------------------------------ Tier 3: Behavioural Closures
    o.mechanism(
        "microenvironment_transport",
        closures=["biofvm_2d_lod_stencil"],
        credential="rank 2: Ghaffarizadeh et al. (2018) & BioFVM_solvers.cpp:302-452",
        tier=3,
        channel="continuous",
        epistemic_status="supported_mechanism",
        sets=("voxels.chem_grad_x", "voxels.chem_grad_y"),
        joining_rule="Executed first each step before cellular secretion/uptake and phenotype rules.",
        idealisations=("2D equatorial planar slice dz=20 um (BioFVM_microenvironment.cpp:1172)",),
        generative_process=(
            "Dissolved oxygen and tumour-secreted immunostimulatory factor spread between adjacent "
            "finite-volume voxels along local concentration gradients while decaying at constant first-order "
            "rates and relaxing toward the outer Dirichlet oxygen bath on boundary faces."
        ),
        consequences=(
            "Creates radial oxygen depletion inside dense spheroids and outwards-pointing chemokine "
            "gradients guiding immune infiltration. Damped unconditionally by positive diffusion and decay."
        ),
    )
    o.mechanism(
        "cellular_uptake_secretion",
        closures=["biofvm_backward_euler_coupling"],
        credential="rank 2: Ghaffarizadeh et al. (2018) & BioFVM_basic_agent.cpp:313-348",
        tier=3,
        channel="continuous",
        epistemic_status="supported_mechanism",
        sets=("tumour_cells.local_o2", "immune_cells.local_o2"),
        joining_rule="Runs after diffusion; updates local voxel densities and cell-sampled oxygen.",
        idealisations=("Dead tumour cells keep secreting chemokine at 10/min per cancer_immune_2D.cpp:537",),
        generative_process=(
            "Active tumour and immune cells consume oxygen from their surrounding voxels in proportion to "
            "cell volume and local concentration, while tumour cells secrete immunostimulatory factor up to "
            "its dimensionless saturation density."
        ),
        consequences=(
            "Couples cellular biomass back to oxygen depletion, triggering hypoxic arrest and necrosis in "
            "the spheroid interior once radius exceeds the oxygen diffusion length."
        ),
    )
    o.mechanism(
        "tumour_o2_phenotype",
        closures=["physicell_live_o2_ramp_smooth"],
        credential="rank 3: Ghaffarizadeh et al. (2018) & PhysiCell_standard_models.cpp:789-912",
        tier=3,
        channel="smooth_switch",
        epistemic_status="supported_mechanism",
        sets=("tumour_cells.radius",),
        joining_rule="Competing-hazard allocation prevents negative tumour stocks within one step.",
        idealisations=("Smooth sigmoid stand-ins replace hard O2 kinks and stochastic cycle rolls.",),
        generative_process=(
            "Each tumour cell scales its proliferation rate linearly with local oxygen above 5 mmHg and "
            "inherited oncoprotein level, arrests into quiescence under hypoxia, and enters necrosis below "
            "5 mmHg while apoptotic and necrotic pools clear over their biological lifespans."
        ),
        consequences=(
            "Generates the three-zone spheroid geometry (outer proliferating rim, intermediate quiescent "
            "shell, inner necrotic core) measured in Browning et al. (2021). Damped by oxygen depletion."
        ),
    )
    o.mechanism(
        "cell_mechanics_2d",
        closures=["physicell_repulsion_adhesion_ab2"],
        credential="rank 3: Ghaffarizadeh et al. (2018) & PhysiCell_cell.cpp:846-1070",
        tier=3,
        channel="continuous",
        epistemic_status="supported_mechanism",
        sets=("tumour_cells.pos_x", "tumour_cells.pos_y", "tumour_cells.vel_x", "tumour_cells.vel_y"),
        joining_rule="Evaluates pairwise repulsion/adhesion and smooth domain walls in overdamped 2D.",
        idealisations=("Safe-sqrt distance regularization eps=1e-5 um prevents reverse-mode NaN at d=0.",),
        generative_process=(
            "Overlapping tumour cells push apart via quadratic soft-sphere repulsion while nearby cells "
            "within 1.25 contact radii pull together via adhesion, establishing a confluent equilibrium "
            "spacing of 1.9048 cell radii and relaxing tissue compression radially outward."
        ),
        consequences=(
            "Converts cell-volume growth and proliferation in the outer rim into measurable spheroid "
            "radius expansion R(t) while conserving pairwise linear momentum."
        ),
    )
    o.mechanism(
        "immune_chemotaxis_docking",
        closures=["ozik_2019_biased_ou_chemotaxis"],
        credential="rank 3: Ozik et al. (2019) & pc4cancerimmune cancer_immune_2D.cpp:696-890",
        tier=3,
        channel="smooth_switch",
        epistemic_status="possible_mechanism",
        sets=(
            "immune_cells.pos_x",
            "immune_cells.pos_y",
            "immune_cells.vel_x",
            "immune_cells.vel_y",
            "immune_cells.mot_x",
            "immune_cells.mot_y",
        ),
        joining_rule="Reads aggregate live_tumour_total for activation and voxel chemokine gradients.",
        idealisations=("Smooth exponential persistence replaces discontinuous Bernoulli tumble gate.",),
        generative_process=(
            "Free cytotoxic immune cells blend persistent chemotaxis up the immunostimulatory factor "
            "gradient (controlled by migration bias b) with random exploration, dock smoothly onto nearby "
            "live tumour cells exceeding the oncoprotein threshold, detach at rate 1/T_attach, and undergo "
            "background apoptosis at rate d1."
        ),
        consequences=(
            "Controls immune infiltration speed, tumour periphery docking occupancy, and overshoot risk "
            "into flat-gradient necrotic cores. Damped by finite immune persistence and apoptosis."
        ),
    )
    o.mechanism(
        "immune_tumour_killing",
        closures=["ozik_2019_oncoprotein_contact_kill"],
        credential="rank 3: Ozik et al. (2019) & pc4cancerimmune cancer_immune_2D.cpp:794-861",
        tier=3,
        channel="smooth_switch",
        epistemic_status="possible_mechanism",
        joining_rule="Transfers live tumour mass strictly into apoptotic pool via competing-hazard cap.",
        idealisations=("Smooth oncoprotein ramp replaces hard p > p_threshold branching.",),
        generative_process=(
            "Docked cytotoxic immune cells induce apoptosis in contacted live tumour cells at rate "
            "r_kill scaled smoothly by tumour antigenicity (p - p_threshold) / (2 - p_threshold), "
            "converting live tumour mass into the apoptotic clearance pool."
        ),
        consequences=(
            "Drives tumour regression and clonal selection against high-oncoprotein tumour cells, "
            "creating the shrinking viable immunotherapy regions mapped in Ozik et al. (2019)."
        ),
    )

    # ------------------------------------------------------------------ Flows (Tier-0 double entry)
    o.flow(
        "o2_diffuse",
        {"src.o2_mass": -1.0, "dst.o2_mass": 1.0},
        mechanism="microenvironment_transport",
        relation="voxel_diffusion",
    )
    o.flow(
        "chem_diffuse",
        {"src.chem_mass": -1.0, "dst.chem_mass": 1.0},
        mechanism="microenvironment_transport",
        relation="voxel_diffusion",
    )
    o.flow(
        "o2_decay_and_bc",
        {"voxels.o2_mass": -1.0, "voxels.o2_reservoir": 1.0},
        mechanism="microenvironment_transport",
    )
    o.flow(
        "chem_decay",
        {"voxels.chem_mass": -1.0, "voxels.chem_reservoir": 1.0},
        mechanism="microenvironment_transport",
    )
    o.flow(
        "tumour_o2_uptake",
        {"dst.o2_mass": -1.0, "src.o2_taken": 1.0},
        mechanism="cellular_uptake_secretion",
        relation="tumour_voxel_link",
    )
    o.flow(
        "immune_o2_uptake",
        {"dst.o2_mass": -1.0, "src.o2_taken": 1.0},
        mechanism="cellular_uptake_secretion",
        relation="immune_voxel_link",
    )
    o.flow(
        "tumour_chem_secrete",
        {"dst.chem_reservoir": -1.0, "dst.chem_mass": 1.0},
        mechanism="cellular_uptake_secretion",
        relation="tumour_voxel_link",
    )
    o.flow(
        "tumour_mitosis",
        {"tumour_cells.birth_pool": -1.0, "tumour_cells.live_prolif": 1.0},
        mechanism="tumour_o2_phenotype",
    )
    o.flow(
        "tumour_arrest",
        {"tumour_cells.live_prolif": -1.0, "tumour_cells.live_quiescent": 1.0},
        mechanism="tumour_o2_phenotype",
    )
    o.flow(
        "tumour_necrosis_from_q",
        {"tumour_cells.live_quiescent": -1.0, "tumour_cells.necrotic": 1.0},
        mechanism="tumour_o2_phenotype",
    )
    o.flow(
        "tumour_bg_apoptosis",
        {"tumour_cells.live_prolif": -1.0, "tumour_cells.apoptotic": 1.0},
        mechanism="tumour_o2_phenotype",
    )
    o.flow(
        "tumour_apop_clear",
        {"tumour_cells.apoptotic": -1.0, "tumour_cells.cleared": 1.0},
        mechanism="tumour_o2_phenotype",
    )
    o.flow(
        "tumour_nec_clear",
        {"tumour_cells.necrotic": -1.0, "tumour_cells.cleared": 1.0},
        mechanism="tumour_o2_phenotype",
    )
    o.flow(
        "immune_dock_flow",
        {"immune_cells.alive_free": -1.0, "immune_cells.alive_docked": 1.0},
        mechanism="immune_chemotaxis_docking",
    )
    o.flow(
        "immune_apoptosis_flow",
        {"immune_cells.alive_free": -1.0, "immune_cells.apoptotic": 1.0},
        mechanism="immune_chemotaxis_docking",
    )
    o.flow(
        "immune_apop_clear",
        {"immune_cells.apoptotic": -1.0, "immune_cells.cleared": 1.0},
        mechanism="immune_chemotaxis_docking",
    )
    o.flow(
        "immune_kill_prolif",
        {"dst.live_prolif": -1.0, "dst.apoptotic": 1.0},
        mechanism="immune_tumour_killing",
        relation="immune_tumour_contact",
    )
    o.flow(
        "immune_kill_quiescent",
        {"dst.live_quiescent": -1.0, "dst.apoptotic": 1.0},
        mechanism="immune_tumour_killing",
        relation="immune_tumour_contact",
    )

    # ------------------------------------------------------------------ Observations & Feedback (C3)
    o.observation(
        "live_tumour_total",
        reads=("tumour_cells.live_prolif", "tumour_cells.live_quiescent"),
        credential="rank 1: definition of live tumour burden (Ozik 2019:381)",
        tier=0,
        published=True,
    )
    o.observation(
        "tumour_outer_radius",
        reads=(
            "tumour_cells.live_prolif",
            "tumour_cells.live_quiescent",
            "tumour_cells.apoptotic",
            "tumour_cells.necrotic",
            "tumour_cells.pos_x",
            "tumour_cells.pos_y",
        ),
        credential="rank 1: equivalent circular equatorial radius R = sqrt(Area/pi) (Browning 2021:246)",
        tier=0,
        published=True,
    )
    o.observation(
        "inhibited_radius_ratio",
        reads=("tumour_cells.live_prolif", "tumour_cells.live_quiescent", "tumour_cells.necrotic"),
        credential="rank 1: linear relative inhibited radius phi = R_i / R (Browning 2021:272)",
        tier=0,
    )
    o.observation(
        "necrotic_radius_ratio",
        reads=("tumour_cells.live_prolif", "tumour_cells.live_quiescent", "tumour_cells.necrotic"),
        credential="rank 1: linear relative necrotic core radius eta = R_n / R (Browning 2021:272)",
        tier=0,
    )

    # ------------------------------------------------------------------ Tier 2: Validation Targets (C4)
    t1_5k = BROWNING_TABLE1_WM983B[5000]
    o.regularity(
        "browning_wm983b_limiting_r",
        credential="rank 3: Browning et al. (2021) Table 1 (WM983b IC=5000 Day 18, n=20)",
        reference=t1_5k["R_um"],
        statistic="Limiting outer spheroid radius R in um",
        observation="tumour_outer_radius",
        summary="end",
        role="held_out",
        kind="shape",
    )
    o.regularity(
        "browning_wm983b_limiting_phi",
        credential="rank 3: Browning et al. (2021) Table 1 (WM983b IC=5000 Day 18, n=20)",
        reference=t1_5k["phi"],
        statistic="Limiting relative inhibited radius phi = R_i / R",
        observation="inhibited_radius_ratio",
        summary="end",
        role="held_out",
        kind="shape",
    )
    o.regularity(
        "browning_wm983b_limiting_eta",
        credential="rank 3: Browning et al. (2021) Table 1 (WM983b IC=5000 Day 18, n=20)",
        reference=t1_5k["eta"],
        statistic="Limiting relative necrotic radius eta = R_n / R",
        observation="necrotic_radius_ratio",
        summary="end",
        role="held_out",
        kind="shape",
    )
    o.regularity(
        "ozik_2019_stable_control",
        credential="rank 3: Ozik et al. (2019:428) 2D cancer-immune stable threshold N_final <= 900",
        reference=float(ci.initial_tumour_count_2d_stated),
        statistic="Day-21 live tumour cell count under active immune surveillance",
        observation="live_tumour_total",
        summary="end",
        role="held_out",
        kind="response",
    )

    o.claim(
        "docked_immune_reduces_tumour",
        cause="sum(immune_cells.alive_docked)",
        effect="live_tumour_total",
        sign="-",
        lag="within_step",
        credential="rank 2: Ozik et al. (2019:442) contact-mediated immune killing mechanism",
    )

    o.opening(
        description=(
            "Hex-packed 2D tumour disc (R=250 um, 889 cells in production) inside 1500 x 1500 um "
            "physioxic oxygen bath (38 mmHg) with 125 cytotoxic immune cells seeded in annular ring."
        ),
        sources=[
            "Ghaffarizadeh et al. (2018) PLoS Comput Biol 14(2):e1005991",
            "Ozik et al. (2019) Mol Syst Des Eng 4(4):747-760",
            "Browning et al. (2021) eLife 10:e73020 (994 confocal melanoma spheroids)",
        ],
        vintage="2026-12-10",
    )
    return o


DEFAULT_TOML_PATH = Path(__file__).resolve().parent / "physicell_2d_mads.toml"


def write_ontology_toml(
    out_path: Path | None = None,
    *,
    nx: int = 15,
    ny: int = 15,
    n_tumour: int = 48,
    n_immune: int = 12,
) -> Path:
    """Build, check, and serialize the canonical ontology to TOML."""
    onto = build_physicell_2d_ontology(nx=nx, ny=ny, n_tumour=n_tumour, n_immune=n_immune)
    onto.check()
    target = out_path or DEFAULT_TOML_PATH
    target.write_text(to_toml(onto), encoding="utf-8")
    return target
