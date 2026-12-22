<!-- ontology:not-a-mechanism-proposal: repository landing page, detailed tier declarations live in docs/deep-read-and-ontology-spec.md -->
<!-- mechanism-card:not-a-mechanism-proposal: repository landing page, mechanism cards live in docs/deep-read-and-ontology-spec.md -->

<p align="center">
  <img src="docs/assets/hero-banner.jpg" alt="physicell-mads: Differentiable 2D Multicellular and Tumour-Immune Simulator" width="100%">
</p>

<p align="center">
  <a href="https://github.com/murzua7/physicell-mads/actions/workflows/ci.yml"><img alt="Continuous integration" src="https://github.com/murzua7/physicell-mads/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <img alt="Version 1.0.0" src="https://img.shields.io/badge/version-1.0.0-1b5e7a">
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-3776ab?logo=python&logoColor=white">
  <img alt="float64 throughout" src="https://img.shields.io/badge/precision-float64-0ea5e9">
  <a href="LICENSE"><img alt="License: BSD 3-Clause" src="https://img.shields.io/badge/license-BSD%203--Clause-blue"></a>
  <a href="https://github.com/murzua7/mads-jax"><img alt="Built on mads-jax" src="https://img.shields.io/badge/built%20on-mads--jax-6250d6"></a>
  <a href="https://arxiv.org/abs/2612.22657"><img alt="MADS Paper arXiv:2612.22657" src="https://img.shields.io/badge/arXiv-2612.22657-b31b1b"></a>
</p>

<p align="center">
  <a href="docs/handbook/physicell-mads-handbook.pdf"><b>Handbook (PDF)</b></a> ·
  <a href="docs/handbook.md"><b>Handbook Overview</b></a> ·
  <a href="examples/worked_example.py"><b>Worked Example</b></a> ·
  <a href="docs/ablation_and_freeze_report.pdf"><b>Benchmark Report</b></a> ·
  <a href="THIRD_PARTY_NOTICES.md"><b>Third-Party Notices</b></a> ·
  <a href="https://github.com/murzua7/mads-jax"><b>mads-jax</b></a>
</p>

---

**`physicell-mads`** is an open-source (BSD 3-Clause), double-precision differentiable two-dimensional multicellular and tumour-immune simulator written in Python and JAX. It implements the biological domain testbed of the **Multi-Agent Differentiable Simulators (MADS)** framework ([Urzúa, Calinescu, and Wooldridge, 2026, `arXiv:2612.22657`](https://arxiv.org/abs/2612.22657)) directly on top of [`mads-jax`](https://github.com/murzua7/mads-jax).

Every biological equation, physical transport constant, and spatial operator is ported directly from peer-reviewed **PhysiCell**, **BioFVM**, and **`pc4cancerimmune`** publications and reference code with zero invented biology. Wrapping those dynamics in `mads-jax` separates unlearnable conservation laws from trainable biological rates so exact gradients flow cleanly through multi-week tumour growth and immunotherapy rollouts.

> **Independent port notice (BSD 3-Clause condition 3):** `physicell-mads` is an independent differentiable reimplementation of published PhysiCell and BioFVM specifications. It is not affiliated with, endorsed by, or promoted by Paul Macklin, the PhysiCell Project, or the BioFVM Project.

---

## Design and Core Capabilities

Classical C++ multicellular simulators such as PhysiCell and BioFVM model heterogeneous cell cycles, spatial oxygen depletion, necrotic core formation, and immune chemotaxis faithfully. However, discrete thresholds and non-differentiable memory layouts block exact automatic differentiation, requiring thousands of black-box rollouts for parameter estimation, Bayesian uncertainty quantification, and immunotherapy design. Conversely, unconstrained neural surrogates or soft-penalty physics-informed networks can fit historical tumour curves while silently leaking biomass and inventing **phantom cures** during treatment optimisation.

`physicell-mads` resolves both failure modes by uniting published multicellular physics with `mads-jax` structural confinement:

- **Four-level ontology (`C0` to `C5` certified).** Unlearnable conservation laws (oxygen mass, chemokine mass, tumour cell mass, immune cell mass, radial shell ordering $0 \le \eta \le \phi < 1$, and pairwise action-reaction), dated biophysical constants, empirical validation targets, and trainable biological rates are declared separately and checked before execution.
- **Upstream C++ physics parity.** Matches compiled C++ `PhysiCell v1.14.2` and `BioFVM v1.1.7` to `1.52e-15` on dissolved oxygen concentration and `5.05e-12 um` on cell positions.
- **Exact 64-bit gradients and GPU throughput.** Replaces discrete threshold switches with 19 named smooth approximations at fixed widths, raising gradient cosine alignment against central finite differences from `0.1874` (17 of 72 sign flips) to `0.999998` (0 of 72 flips). On one NVIDIA GH200 GPU, forward rollouts run `22.3x` faster (`0.0547 s`) and five-parameter Jacobians run `80.6x` faster (`0.1512 s`) than 8-core compiled C++ OpenMP.
- **Structural confinement during counterfactual optimisation.** Under gradient-based immunotherapy design, confined simulation preserves biomass conservation (`6.46e-16` residual, `0.29` surviving tumour cells). Relaxing smoothing widths, permitting mass leaks, or relying on soft penalty terms understates true Day-21 surviving tumour burden by `79.9%` to `87.9%` (`57.1` to `138.1` surviving cells).
- **Out-of-sample melanoma evaluation.** Evaluated against 994 public confocal melanoma spheroids from Browning et al. (2021) (CC-BY-4.0) under a pre-registered training, validation, and held-out test split. On 538 held-out observations from the unseen `WM793b` cell line, the confined simulator (`0.21011`, `0` ordering violations) outperforms neural (`Neural ODE 0.25474`, `GRU 0.23328`) and unconfined (`0.21442`, `6` violations) baselines (`P = 1.000`).

---

## Minimal Example

The snippet below constructs the two-dimensional tumour-immune simulator, runs six coupled microenvironment and cell steps in 64-bit floating-point precision, and verifies all six model-class criteria.

A complete six-step tutorial covering ontology checks, four-ledger conservation verification, gradient validation against central finite differences, parameter recovery, and structural auditing is provided in [`examples/worked_example.py`](examples/worked_example.py) and in [The `physicell-mads` Handbook](docs/handbook/physicell-mads-handbook.pdf):

```python
import jax
import mads_jax
from mads_jax.audit import audit
from mads_jax.simulate import simulate

from physicell_mads.model import (
    build_physicell_2d_model,
    make_2d_dates,
    make_2d_inputs,
    make_2d_opening,
)
from physicell_mads.ontology import build_physicell_2d_ontology

mads_jax.enable_float64()
onto = build_physicell_2d_ontology(nx=9, ny=9, n_tumour=16, n_immune=4)
assert onto.check() == []

model = build_physicell_2d_model(onto, dt_min=6.0)
state, statics = make_2d_opening(model, nx=9, ny=9)
inputs, dates = make_2d_inputs(onto, steps=6), make_2d_dates(steps=6)

final, traj = simulate(
    model, model.init_params(), state, statics,
    steps=6, inputs=inputs, dates=dates, key=jax.random.PRNGKey(0),
)
print(audit(model, trajectory=traj).table_row())  # C0-C5 certified (MADS)
```

---

## Documentation and Reports

Architectural specifications, physical constant citations, benchmark results, and runnable code examples are included in the repository.

- **[The `physicell-mads` Handbook (PDF)](docs/handbook/physicell-mads-handbook.pdf)** ([Markdown overview](docs/handbook.md) · [LaTeX source](docs/handbook/physicell-mads-handbook.tex)): technical monograph detailing the four certainty levels, implicit Thomas reaction-diffusion solver, contractive binary-tree mitosis, empirical evaluation, limitations, and a six-step worked example.
- **[Ablation Benchmarks and Out-of-Sample Evaluation Report (PDF)](docs/ablation_and_freeze_report.pdf)**: complete confinement, gradient alignment, scaling, optimal therapy scheduling, reverse stress testing, and melanoma holdout evaluation generated directly from raw JSON results.
- **[Source Specification](docs/deep-read-and-ontology-spec.md)**: file-and-line citations to upstream PhysiCell, BioFVM, Ozik et al., and Browning et al.

---

## Verified Empirical Summary

All core physics modules in this release remain frozen during out-of-sample evaluation with zero post-evaluation simulator edits.

| Benchmark | Verified Measurement | Notes and Honest Scope |
|---|---|---|
| **Confinement Safety** | Confined `0.29 -> 0.29` cells (`6.46e-16` gap) vs Unconfined / PINN `57.1` to `138.1` (`-79.9%` to `-87.9%` understatement) | Eliminates phantom cures during gradient immunotherapy design |
| **Hard vs Smooth Gradients** | Ozik 6D cosine `0.1874 -> 0.999998` (`17/72 -> 0/72` flips), Browning 5D `0.8066 -> 1.000000` | Verified against central finite differences in 64-bit precision |
| **GPU Speed and C++ Parity** | `1.52e-15` oxygen parity, `22.3x` forward (`0.0547s`) and `80.6x` 5-JVP (`0.1512s`) on 1 GH200 vs 8-core C++ | On identical 8-core CPUs, compiled C++ wins single-rollout speed (`1.219s` vs `5.252s`) |
| **Bayesian Uncertainty** | 24 chains, `2,640` draws: `max R-hat = 1.0094`, `min bulk ESS = 1,179.1`, `1` divergence (`0.038%`) | Volume-preserving quadratic-shear transport map plus hybrid MCMC |
| **Dynamic Control and Stress** | 14-bin equal-dose therapy cuts Day-21 tumour `-31.7%`, minimal relapse shock `-21.0%` | Reverse stress test auto-discovers oncoprotein loss (`63.9%` share) |
| **Held-Out `WM793b` (`n=538`)** | Confined simulator `0.21011` (`0` viol.) beats Neural ODE (`0.25474`), GRU (`0.23328`), Unconfined (`0.21442`) | Analytical 3D Greenspan (`0.18219`) edges 2D monolayer on pooled cross-line hypoxia onset |

---

## Architecture

The package separates physical transport, off-lattice mechanics, model declarations, empirical benchmarks, and verification into modular components.

| Path | Role |
|---|---|
| `physicell_mads/ontology.py`, `model.py` | Four-level biological ontology (`physicell_2d_mads.toml`) and full `C0` to `C5` audited model |
| `physicell_mads/biofvm_2d.py` | Double-precision 2D implicit locally one-dimensional Thomas reaction-diffusion solver |
| `physicell_mads/mechanics_2d.py` | Pairwise repulsion-adhesion potentials, zero-distance gradient guards, elastic docking springs |
| `physicell_mads/spheroid_2d.py` | Multi-week 2D melanoma spheroid simulator with contractive binary-tree mitosis and parabolic relay |
| `physicell_mads/cancer_immune_2d.py` | 21-day Ozik et al. (2019) six-parameter tumour-immune benchmark engine |
| `physicell_mads/browning_data.py`, `data/` | Bundled CC-BY-4.0 Browning et al. (2021) dataset (`994` spheroids) and leak-free split loader |
| `physicell_mads/uncertainty.py`, `ablations/` | Quadratic-shear Bayesian inference and confinement, speed, and control benchmark suites |
| `parity/` | Optional C++ parity and wall-time benchmark drivers against a local `MathCancer/PhysiCell` checkout |
| `examples/worked_example.py` | Runnable six-step walkthrough tested automatically in continuous integration |

---

## Install and Run

The package requires Python 3.12 or newer and installs cleanly with `pip`.

```bash
git clone https://github.com/murzua7/physicell-mads.git
cd physicell-mads
python -m pip install -e . pytest ruff

# Run the six-step worked example (~13 s on CPU)
python examples/worked_example.py

# Run all 33 tests against the bundled public CC-BY-4.0 Browning dataset
pytest -q tests
```

For CUDA 12 GPU acceleration, install the `cuda12` extra (`python -m pip install -e ".[cuda12]"`).

---

## Citing

If you use `physicell-mads` in your research, please cite the **Multi-Agent Differentiable Simulators (MADS)** paper and **`mads-jax`** (metadata also provided in [`CITATION.cff`](CITATION.cff)), together with the upstream **PhysiCell**, **BioFVM**, **Ozik et al.**, and **Browning et al.** papers.

```bibtex
@article{urzua2026mads,
  author        = {Urz{\'u}a, Matias and Calinescu, Anisoara and Wooldridge, Michael},
  title         = {Multi-Agent Differentiable Simulators},
  journal       = {arXiv preprint arXiv:2612.22657},
  year          = {2026},
  eprint        = {2612.22657},
  archivePrefix = {arXiv}
}

@software{urzua2026madsjax,
  author  = {Urz{\'u}a, Matias},
  title   = {mads-jax: Multi-Agent Differentiable Simulators in JAX},
  year    = {2026},
  url     = {https://github.com/murzua7/mads-jax}
}
```

Upstream domain papers:
- Ghaffarizadeh, Heiland, Friedman, Mumenthaler, and Macklin (2018), *PhysiCell: An Open Source Physics-Based Cell Simulator for 3-D Multicellular Systems*, *PLOS Computational Biology* 14(2):e1005991 (`10.1371/journal.pcbi.1005991`).
- Ghaffarizadeh, Friedman, and Macklin (2016), *BioFVM: an efficient parallelized diffusive transport solver for 3-D biological simulations*, *Bioinformatics* 32(8):1256-1258 (`10.1093/bioinformatics/btv730`).
- Ozik, Collier, Wozniak, Macal, Cockrell, Friedman, Ghaffarizadeh, Heiland, An, and Macklin (2018), *High-throughput cancer hypothesis testing with an integrated PhysiCell and EMEWS workflow*, *BMC Bioinformatics* (`PMC6302449`).
- Ozik, Collier, Heiland, An, and Macklin (2019), *Learning-accelerated discovery of immune-tumour interactions*, *Molecular Systems Design and Engineering* (`PMC6690424`).
- Browning, Sharp, Murphy, Gunasingh, Lawson, Burrage, Haass, and Simpson (2021), *Quantitative analysis of tumour spheroid structure*, *eLife* 10:e73020 (`10.7554/eLife.73020`).

---

## License

`physicell-mads` is released under the **BSD 3-Clause License** (see [LICENSE](LICENSE)), matching upstream `PhysiCell` and `BioFVM`. Full upstream copyright notices, license texts, and CC-BY-4.0 dataset provenance are recorded in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
