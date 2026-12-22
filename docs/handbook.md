# The `physicell-mads` Handbook

A standalone plain-language handbook explaining what `physicell-mads` is, how it builds on
[`mads-jax`](https://github.com/murzua7/mads-jax) and the Multi-Agent Differentiable
Simulators (MADS) framework (Urzúa, Calinescu, and Wooldridge, 2026,
[`arXiv:2612.22657`](https://arxiv.org/abs/2612.22657)), how its differentiable
reaction-diffusion and off-lattice mechanics solvers work, what the benchmark evaluation
proved, and a complete six-step worked code example verified automatically in continuous
integration.

- [Download the 7-page handbook PDF](handbook/physicell-mads-handbook.pdf)
- [View the LaTeX source](handbook/physicell-mads-handbook.tex)
- [View the derived number list](handbook/derived.txt)
- [Run the complete six-step worked example](../examples/worked_example.py)

## Sections covered

The handbook is structured in six parts, moving from biological architecture and solvers to empirical benchmarks and a step-by-step code walkthrough.

1. **Architecture and Integration with `mads-jax`**: why classical C++ multicellular
   simulators block gradient-based calibration and control, and how layering published
   PhysiCell and BioFVM physics atop `mads-jax` enforces conservation by construction.
2. **Four Certainty Levels and Module Map**: unlearnable conservation laws (oxygen,
   chemokine, tumour cell mass, immune cell mass, radial shell ordering, and pairwise
   action-reaction), dated biophysical constants, empirical targets, trainable biological
   rates, and all 17 source modules (9,847 lines) plus 9 test suites (1,422 lines).
3. **Differentiable Physics Solvers and Gradient Stability**: implicit locally
   one-dimensional Thomas tridiagonal diffusion sweeps, zero-distance gradient guards,
   and the contractive binary-tree plus local parabolic overflow relay that eliminated
   gradient blow-up over multi-week growth.
4. **Key Empirical Findings**: confinement preventing phantom cures during immunotherapy
   optimisation, hard-vs-smooth gradient verification, hardware-fair GPU speedups versus
   C++, converged quadratic-shear Bayesian uncertainty quantification, dynamic therapy and
   reverse stress testing, and held-out evaluations on melanoma spheroids.
5. **Scope, Limitations, and Licensing**: honest two-dimensional monolayer boundaries,
   quadratic pairwise mechanics scaling, BSD 3-Clause license matching upstream PhysiCell
   and BioFVM, and non-endorsement compliance.
6. **Worked Example: Building, Differentiating, Fitting, and Auditing a 2D Tumour-Immune
   Simulator Step by Step**: complete six-step code walkthrough with live measured
   outputs (10-digit gradient parity, exact parameter recovery, and full six-criterion
   certification).
