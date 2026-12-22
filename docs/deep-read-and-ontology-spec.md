# Source Specification and Four-Tier Ontology (`physicell-mads`)

Repository: `physicell-mads` (open-source BSD 3-Clause Multi-Agent Differentiable Simulator built on `mads-jax`)
Primary published sources and upstream reference code:

1. Ghaffarizadeh et al. (2018), *PLOS Computational Biology* 14(2):e1005991 (`10.1371/journal.pcbi.1005991`).
2. Ozik et al. (2018), *BMC Bioinformatics* 19(Suppl 18):483 (`PMC6302449`).
3. Ozik et al. (2019), *Molecular Systems Design and Engineering* 4(4):747-760 (`PMC6690424`).
4. Browning et al. (2021), *eLife* 10:e73020 (`PMC8741212`) and `data/browning2021_confocal_spheroids.csv` (994 fixed confocal melanoma spheroids, CC-BY-4.0).
5. Upstream reference repositories: `MathCancer/PhysiCell v1.14.2` (`BioFVM v1.1.7`, BSD 3-Clause) and `MathCancer/pc4cancerimmune v1.6.0` (BSD 2-Clause).

---

## 1. Key Deep-Read Findings Shaping Architecture and Ontology

1. **Exact PhysiCell time scales and 2D slice volume:** Default steps are `diffusion_dt = 0.01` min, `mechanics_dt = 0.1` min, and `phenotype_dt = 6.0` min (`PhysiCell_constants.cpp:74-76`). In 2D (`simulate_2D = true`), `dx = dy = 20` um and `z in [-10, 10]` um (`BioFVM_microenvironment.cpp:1172-1176`), so each 2D voxel keeps volume `dV = 8000` um^3 (`BioFVM_mesh.cpp:784`).
2. **Exact BioFVM 2D diffusion-decay operator:** `BioFVM_solvers.cpp:302-452` runs implicit Locally One-Dimensional (LOD) Thomas tridiagonal sweeps along x then y with `c1 = dt * D / dx^2`, `c2 = 0.5 * dt * decay`, natural zero-flux Neumann end diagonals `1 + c1 + c2`, and outer Dirichlet overwrites before x-sweep, before y-sweep, and after final sweep. Oxygen (`D = 100,000` um^2/min, `decay = 0.1` /min, Dirichlet `38.0` mmHg) has diffusion length `1000` um; immunostimulatory factor (`D = 1000` um^2/min, `decay = 0.016` /min, zero-flux Neumann) has diffusion length `250` um.
3. **Critical C++ quirks documented before parity checks:**
   - In both `pc4cancerimmune` (`cancer_immune_2D.cpp:780`) and `PhysiCell v1.14.2` (`cancer_immune_3D.cpp:596`), `return true;` sits outside `if (UniformRandom() < ...)` inside `immune_cell_attempt_attachment`, pausing motility for one mechanics step whenever any live antigenic neighbor lies within `18` um even if attachment fails.
   - Dead cancer cells keep secreting immunostimulatory factor at `10.0` /min until cleared (`cancer_immune_2D.cpp:534-539`), while oxygen uptake drops to `0.10x` (`PhysiCell_cell.cpp:377`).
   - `pc4cancerimmune v1.6.0` lacked auto-detach on cell removal, causing `39` of `270` simulations in Ozik (2018:487) to crash; our symmetric Tier-0 graph eliminates that bug by construction.
4. **Critical Browning et al. (2021) observable and data findings:**
   - `phi = R_i / R` and `eta = R_n / R` are **linear relative radii**, NOT area or volume fractions (`browning-2021-spheroids.md:224,272`), satisfying `0 <= eta <= phi < 1`.
   - Incubator oxygen tension `pO2` is NOT stated in Browning (2021); `38.0` mmHg physioxia is imported strictly as a dated Tier-1 PhysiCell input, never attributed to Browning (2021).
   - Browning's `N_0 in {2500, 5000, 10000}` are 3D seeding counts; a 2D equatorial disc scales geometrically as `N_0^(2/3)` (`1 : 1.587 : 2.520`).
   - Classical Greenspan Eq. (6) predicts a cubic Phase 3 curve whose fitted `R_c` drifts downward over time (`145-156` um in Table 1 vs observed onset `237-254` um), whereas empirical Phase 3 `(R, phi, eta)` is approximately linear and seeding-invariant (`p = 0.56` in `WM983b`, `p = 0.36` in `WM793b`).
5. **Ozik et al. (2019) supercomputer benchmark foil:** 2D domain `[-750, 750]^2` um (`75 x 75` voxels), `889` exact hex-packed opening tumour cells (stated `900`) growing for `14` days (`20,160` min), then `125` immune cells introduced in an annular ring (`R_tumor + 30` to `R_tumor + 105` um) for `7` days (`30,240` min total). Ozik (2019) evaluated `74,140` PhysiCell simulations (`120,000-144,000` CPU core-hours on `126` Cray XE6 nodes) across `6` immune parameters (`d1..d6`).

---

## 2. Four-Tier Epistemic Ontology Declarations and Five-Line Mechanism Cards

### Mechanism 1: 2D BioFVM Finite-Volume Transport (`microenvironment_transport`)

## Ontology declaration

**Component:** `physicell_mads/biofvm_2d.py` and `physicell_mads/model.py` (`microenvironment_transport`)
**Tier:** 3
**Credential:** rank 2 (Ghaffarizadeh et al. 2018; `BioFVM_solvers.cpp:302-452`)
**Placement:** swappable-closure
**Ledger:** none: ported verbatim from BioFVM finite-volume PDE discretization with exact mass balance
**Generative process:** Dissolved oxygen and tumour-secreted immunostimulatory factor spread between adjacent finite-volume voxels down concentration gradients while decaying at constant first-order rates and exchanging oxygen with the outer Dirichlet boundary bath. This holds in homogeneous tissue slices where Fickian diffusion dominates advection.
**Consequences:** Generates radial oxygen depletion inside dense spheroids and outwards-pointing chemokine gradients guiding immune cells. Damped unconditionally by positive diffusion and linear decay; failure of damping would require negative diffusivity, barred by parameter bounds.

- Real-world force: Oxygen diffuses inward from surrounding culture medium while tumour-secreted immune signals diffuse outward through extracellular fluid.
- Exact formula: In discrete `mads-jax` form, directed inter-voxel flux equals `scale * relu(m_src - m_dst)` rationed to at most `0.5 * m_src`, while exact BioFVM 2D solves `(I + c1*L + 0.5*dt*lambda*I) rho_mid = rho_n` along x then y with Dirichlet bath `38.0` mmHg on oxygen and zero-flux Neumann on chemokine.
- Hidden trade-off: A 2D equatorial slice (`dz = 20` um) has logarithmic planar diffusion geometry (`R_c ~ sqrt(4 D dO2 / k)`) rather than 3D spherical geometry (`sqrt(6 D dO2 / k)`), shifting effective diffusion length by `sqrt(2/3)`.
- Switch-off effect: Setting diffusion scales to zero traps all oxygen and chemokine inside individual voxels, eliminating radial hypoxic layers and long-range chemotaxis gradients.
- Falsifier: Zero-flux Neumann mass residual exceeds `1e-12` or steady-state oxygen profile departs from analytical decay length `sqrt(D / lambda) = 1000` um.

### Mechanism 2: Oxygen- and Oncoprotein-Dependent Tumour Phenotype (`tumour_o2_phenotype`)

## Ontology declaration

**Component:** `physicell_mads/model.py` (`tumour_o2_phenotype`)
**Tier:** 3
**Credential:** rank 3 (Ghaffarizadeh et al. 2018; `PhysiCell_standard_models.cpp:789-912`; Browning et al. 2021)
**Placement:** swappable-closure
**Ledger:** none: smooth stand-in wraps verbatim PhysiCell piecewise-linear O2 ramps with exact-limit check
**Generative process:** Individual tumour cells scale mitotic division linearly with local dissolved oxygen above `5.0` mmHg and inherited oncoprotein `p`, arrest into viable quiescence when oxygen drops, and enter hypoxic necrosis below `5.0` mmHg (peaking at `2.5` mmHg) while apoptotic and necrotic debris clear over fixed physiological durations. This process generates three-layer spheroid shells whenever spheroid radius exceeds the oxygen penetration depth.
**Consequences:** Couples local oxygen exhaustion to self-limiting radial growth and necrotic core expansion. Damped by oxygen depletion and finite birth-pool conservation; without oxygen arrest, tumour biomass grows exponentially without bound.

- Real-world force: Well-oxygenated outer tumour cells divide rapidly, oxygen-starved middle-layer cells arrest in G1, and anoxic core cells die by necrosis.
- Exact formula: Smooth proliferation multiplier `m_p = S.clip((pO2 - 5.0)/(38.0 - 5.0), 0, 1, tau_o2)`, smooth necrosis multiplier `m_n = S.clip((5.0 - pO2)/2.5, 0, 1, tau_o2)`, mitosis draws `(1 - exp(-p * r_div * m_p * dt)) * live_prolif` capped by `birth_pool`, and arrest vs background apoptosis split exits via competing-hazard exponentiation.
- Hidden trade-off: Smoothing the hard `5.0` mmHg oxygen kink with temperature `tau_o2 = 0.5` mmHg slightly rounds the transition between proliferating and arrested shells.
- Switch-off effect: Turning off oxygen arrest or necrosis produces uniform proliferation across the entire spheroid (`phi = 0, eta = 0`), failing Browning et al. (2021) Table 1.
- Falsifier: Trained 2D model fails to reproduce `0 <= eta <= phi < 1` or fails to match `WM983b` `IC = 5000` Building trajectories better than a flat unstratified growth baseline.

### Mechanism 3: 2D Pairwise Repulsion-Adhesion Mechanics (`cell_mechanics_2d`)

## Ontology declaration

**Component:** `physicell_mads/mechanics_2d.py` and `physicell_mads/model.py` (`cell_mechanics_2d`)
**Tier:** 3
**Credential:** rank 3 (Ghaffarizadeh et al. 2018; `PhysiCell_cell.cpp:846-1070`)
**Placement:** swappable-closure
**Ledger:** none: verbatim PhysiCell quadratic potential with safe-sqrt zero-distance guard
**Generative process:** Neighboring cells within contact distance `R_i + R_j` push apart via quadratic soft-sphere repulsion while cells within `1.25 * (R_i + R_j)` pull together via adhesion, relaxing overcrowded dividing tissue radially outward through overdamped motion (`v = F`). The equilibrium spacing `1.9048 * R_0` holds whenever cells remain confluent without extracellular-matrix tethering.
**Consequences:** Translates mitotic rim proliferation into outer spheroid radius expansion `R(t)` while strictly conserving pairwise linear momentum (`sum(F) = 0`). Damped by overdamped viscosity and smooth virtual domain walls.

- Real-world force: Dividing tumour cells physically push neighbors outward while cell-cell adhesion keeps the tumour mass cohesive.
- Exact formula: Pairwise velocity contribution `((c_rep * max(0, 1 - r/R)^2 - c_adh * max(0, 1 - r/(1.25*R))^2) / r) * (x_i - x_j)` with safe distance `r = sqrt(d2 + eps^2)`, integrated by Adams-Bashforth `x_{t+1} = x_t + 1.5*dt*v_t - 0.5*dt*v_{t-1}`.
- Hidden trade-off: Adding `eps = 1e-5` um inside `sqrt(d2 + eps^2)` rounds forces within `0.0001%` of one cell radius to prevent reverse-mode `NaN` gradients on overlapping or masked slots.
- Switch-off effect: Zeroing repulsion freezes cell coordinates, breaking the link between cell division and physical spheroid radius growth `R(t)`.
- Falsifier: Pairwise momentum sum exceeds `1e-13`, two-cell rest spacing deviates from `1.9047619 * R_0`, or reverse-mode `jax.grad` produces any `NaN` at zero distance.

### Mechanism 4: Biased Persistent Immune Chemotaxis, Docking, and Apoptosis Killing (`immune_chemotaxis_docking` & `immune_tumour_killing`)

## Ontology declaration

**Component:** `physicell_mads/model.py` (`immune_chemotaxis_docking`, `immune_tumour_killing`)
**Tier:** 3
**Credential:** rank 3 (Ozik et al. 2019; `pc4cancerimmune/src/custom_modules/cancer_immune_2D.cpp:696-890`)
**Placement:** swappable-closure
**Ledger:** none: smooth persistence and oncoprotein ramps wrap Ozik 2019 6-parameter closure
**Generative process:** Free cytotoxic effector immune cells steer along the tumour-secreted immunostimulatory factor gradient weighted by migration bias `b`, dock onto nearby antigenic tumour cells at rate `r_attach`, induce tumour apoptosis at rate `r_kill * clip((p - p_threshold)/(2 - p_threshold), 0, 1)`, detach at rate `1 / T_attach`, and undergo background apoptosis at rate `r_apop`. This process holds for single-species effector surveillance without checkpoint exhaustion.
**Consequences:** Controls tumour eradication versus escape and selectively removes high-oncoprotein tumour clones. Damped by finite immune lifespan (`r_apop`), docking occupancy time (`T_attach`), and competing-hazard kill rationing so live tumour mass stays non-negative.

- Real-world force: Cytotoxic immune cells smell chemical distress signals from tumour cells, crawl into the tumour, attach to antigenic targets, and trigger programmed cell death.
- Exact formula: Motility relaxes smoothly via `mot_{t+1} = (1 - alpha_p)*mot_t + alpha_p * speed * b * grad_c / ||grad_c||`; immune killing transfers `(1 - exp(-w * docked * r_kill * S.clip((p - p_th)/(2 - p_th), 0, 1, tau_onco) * dt))` of live tumour mass into `apoptotic`, rationed per tumour cell.
- Hidden trade-off: Replacing PhysiCell's discrete Bernoulli persistence tumble with smooth exponential relaxation removes discrete jump noise during gradient optimization while smoothing stochastic exploration variance.
- Switch-off effect: Setting `r_kill = 0` or `r_attach = 0` turns off immune killing completely, reproducing unopposed spheroid growth.
- Falsifier: Increasing `r_kill` or lowering `p_threshold` fails to reduce Day-21 live tumour mass, or gradient sensitivity ranking contradicts Ozik et al. (2019) (`d1, d2, d3, d4 >> d5, d6`).

### Mechanism 5: Smooth Binary Mitosis Budding and Necrotic Debris Clearance (`spheroid_2d` stand-in)

## Ontology declaration

**Component:** `physicell_mads/spheroid_2d.py` (`spheroid_macro_step`)
**Tier:** 3
**Credential:** rank 3 (Ghaffarizadeh et al. 2018; `PhysiCell_cell.cpp:1395`; Browning et al. 2021 Eq. 3)
**Placement:** swappable-closure
**Ledger:** none: smooth stand-in for discrete PhysiCell binary cell division and necrotic volume decay
**Generative process:** Proliferating rim cells double mass exponentially under local oxygen above `o2_prolif_th`, smoothly bud excess mass into pre-allocated daughter slots along PhysiCell mitotic displacement vectors (`0.55 * r_parent * u_d`), arrest into viable G1 quiescence under intermediate hypoxia, enter necrosis below `5.0` mmHg, and clear necrotic core volume at rate `lambda_debris`. This holds during avascular three-phase spheroid growth before Phase 4 late collapse.
**Consequences:** Produces steady-state spheroid structure `(R_bar, phi_bar, eta_bar)` when outer rim mitotic gain balances inner necrotic clearance while keeping fixed static JAX array shapes (`8 * n_base`) for reverse-mode differentiation. Damped unconditionally by finite oxygen diffusion length and necrotic debris decay.

- Real-world force: Dividing cells on the oxygenated spheroid rim split into pairs of equal-sized daughter cells while dead cells in the hypoxic core break down and shrink.
- Exact formula: Excess parent mass `e = 0.08 * softplus((m_p - 1.05)/0.08)` transfers fraction `min(0.5*e, max(0, 1 - m_d)) / m_p` conservatively into daughter slot `d`, while necrotic mass clears via `dm_clear = (1 - exp(-lambda_debris * dt)) * m_necr`.
- Hidden trade-off: A 3-generation binary tree caps total area expansion at `8x` (`2.83x` radius expansion) per static capacity `8 * n_base`, and smooth budding softens single-cell division instants into continuous mass transfer.
- Switch-off effect: Setting `prolif_rate = 0` halts spheroid growth completely, and setting `lambda_debris = 0` prevents steady-state radius saturation.
- Falsifier: Lineage conservation residual `|sum(m) - m_init - cum_birth|` exceeds `1e-11`, or calibrated 2D PhysiCell-MADS fails to beat the classical Greenspan (1972) continuum baseline on `WM983b` Building and Checking splits.

---

## 3. Goal Ontology and Stage 0 Gap Register (Recursive Model Improvement)

| Goal Element | Stage 0 Status | Predicted Misfit Signature | Rival Signature | Nesting |
|---|---|---|---|---|
| Tier-0 4-ledger conservation & radial ordering (`oxygen`, `chemokine`, `tumour_lineage`, `immune_lineage`) | Implemented | None permitted (Mode-1 bug) | None | Exact |
| BioFVM 2D LOD implicit Thomas solver + backward-Euler uptake (`biofvm_2d.py`) | Implemented | None on 2D slice; 3D spherical factor `sqrt(2/3)` vs 3D | Altered `D_O2` or `U_O2` mimicking 2D-vs-3D factor | Exact 2D BioFVM |
| PhysiCell 2D pairwise repulsion/adhesion + Adams-Bashforth (`mechanics_2d.py`) | Implemented | `O(N^2)` cost past `N ~ 4000` before spatial hash | Coarse `dt` instability mimicking stiffness | Exact `eps -> 0` |
| Full `mads-jax` audited 2D cancer-immune model (`ontology.py` + `model.py`) | Implemented | Explicit edge-diffusion step inside `mads-jax` runs at `dt = 6 min` (needs sub-stepping or LOD hook for full multi-day scale) | Slow diffusion parameter mimicking coarse time step | Sub-step limit |
| C++ `PhysiCell` / `pc4cancerimmune` binary forward parity suite | Pending Stage 1 | Any equation transcription drift vs Macklin C++ | RNG seed variance | Zero-noise deterministic parity |
| Dynamic off-lattice slot-birth reallocation & 3D extension (`N = 18,317`) | Absent (Stage 2+) | Fixed 2D disc capacity caps 10x multi-week radial expansion | Early carrying-capacity saturation | High-capacity limit |

---

## 4. Leak-Free Empirical Backtest Protocols

### A. Browning et al. (2021) Confocal Melanoma Spheroids (`994` spheroids)
- **Building:** `WM983b`, `IC = 5000`, Days `4..18` (`n = 119`).
- **Checking (logged look budget):** `WM983b`, `IC = 2500`, Days `4..21` (`n = 145`, downward 2x seeding extrapolation) plus `WM983b`, `IC = 5000`, Day `21` (`n = 31`, unmodelled Phase 4 decay diagnostic).
- **Locked (unopened until freeze, enforced by `PermissionError` in `browning_data.py`):**
  1. `WM983b`, `IC = 10000`, Days `3..21` (`n = 146`, zero-refit 2x upward extrapolation).
  2. Full `WM793b` panel (`n = 538`, nested cross-cell-line freeze transfer: fit once on `IC = 5000`, evaluate zero-refit on `IC = 2500` and `IC = 10000`).

### B. Ozik et al. (2019) 2D Cancer-Immune Optimization Benchmark
- **Target:** Minimize Day-21 live tumour burden over exact Table 2 6D bounds (`d1..d6`), comparing reverse-mode gradient optimization against Ozik (2019)'s `74,140`-simulation (`120,000-144,000` core-hour) Active Learning + Genetic Algorithm baseline.
- **Canonical checked ontology file:** `physicell_mads/physicell_2d_mads.toml` (generated by `physicell_mads.ontology.write_ontology_toml()`).
