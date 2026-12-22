"""Six-step worked example for physicell-mads (featured in docs/handbook/).

Demonstrates:
1. Checking the four-tier biological ontology in float64.
2. Building the trace-checked 2D tumour-immune model atop mads-jax.
3. Initialising the 2D microenvironment grid, tumour disc, and immune ring.
4. Simulating forward and verifying all four double-entry conservation ledgers.
5. Differentiating surviving tumour mass via reverse-mode jax.grad, verifying
   finite-difference parity, and fitting a parameter via Levenberg-Marquardt.
6. Running the six-criterion MADS structural audit (C0..C5 -> full MADS).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import mads_jax
from mads_jax.audit import audit
from mads_jax.inference import lm_refit
from mads_jax.simulate import simulate

from physicell_mads.model import (
    build_physicell_2d_model,
    make_2d_dates,
    make_2d_inputs,
    make_2d_opening,
)
from physicell_mads.ontology import build_physicell_2d_ontology


def main() -> None:
    # Step 1: Enable float64 precision and verify the four-tier biological ontology
    mads_jax.enable_float64()
    onto = build_physicell_2d_ontology(nx=9, ny=9, n_tumour=16, n_immune=4)
    warnings = onto.check()
    print(f"Step 1 | ontology warnings: {warnings}")

    # Step 2: Build the trace-checked model against the verified ontology
    model = build_physicell_2d_model(onto, dt_min=6.0)
    print(f"Step 2 | build warnings: {model.report.warnings}")
    print(f"Step 2 | ontology hash: {model.ontology_hash[:16]}...")

    # Step 3: Populate the 2D voxel bath, hex-packed tumour disc, and immune ring
    steps = 6
    state, statics = make_2d_opening(model, nx=9, ny=9)
    inputs = make_2d_inputs(onto, steps=steps)
    dates = make_2d_dates(steps=steps)
    raw0 = model.init_params()

    # Step 4: Simulate forward and verify all four double-entry conservation ledgers
    _final, traj = simulate(
        model,
        raw0,
        state,
        statics,
        steps=steps,
        inputs=inputs,
        dates=dates,
        key=jax.random.PRNGKey(0),
    )
    print(
        f"Step 4 | opening live tumour: {float(jnp.sum(state['agents']['tumour_cells']['live_prolif'])):.4f}"
        f" -> final live tumour: {float(traj.observations['live_tumour_total'][-1]):.4f}"
    )
    for ledger, series in sorted(traj.totals.items()):
        abs_drift = float(jnp.max(jnp.abs(series - series[0])))
        rel_drift = abs_drift / max(abs(float(series[0])), 1.0)
        print(f"Step 4 | {ledger} max rel drift: {rel_drift:.2e} (abs {abs_drift:.2e})")

    # Step 5: Reverse-mode jax.grad check + gradient-based parameter recovery
    def live_tumour_curve(raw: dict[str, jax.Array]) -> jax.Array:
        _, tr = simulate(
            model, raw, state, statics, steps=steps, inputs=inputs, dates=dates, key=jax.random.PRNGKey(0)
        )
        return tr.observations["live_tumour_total"]

    def terminal_tumour(log_kill: jax.Array) -> jax.Array:
        raw = dict(raw0, immune_kill_rate=log_kill)
        return live_tumour_curve(raw)[-1]

    log_k0 = raw0["immune_kill_rate"]
    grad_ad = float(jax.grad(terminal_tumour)(log_k0))
    eps = 1e-6
    grad_fd = float((terminal_tumour(log_k0 + eps) - terminal_tumour(log_k0 - eps)) / (2.0 * eps))
    rel_err = abs(grad_ad - grad_fd) / max(abs(grad_fd), 1e-12)
    print(f"Step 5 | d(tumour)/d(log kill_rate): AD={grad_ad:.6e}, FD={grad_fd:.6e}, rel_err={rel_err:.2e}")

    # Recover a planted 2x higher immune_kill_rate using exact-FP64 Levenberg-Marquardt
    true_kill = 2.0 * float(model.values(raw0)["immune_kill_rate"])
    target_curve = live_tumour_curve(dict(raw0, immune_kill_rate=jnp.log(true_kill)))
    fitted_one = lm_refit(
        lambda g, h: live_tumour_curve({**h, **g}) - target_curve,
        {"immune_kill_rate": raw0["immune_kill_rate"]},
        {k: v for k, v in raw0.items() if k != "immune_kill_rate"},
        iterations=12,
    )
    recovered_kill = float(model.values({**raw0, **fitted_one})["immune_kill_rate"])
    print(f"Step 5 | immune_kill_rate true={true_kill:.6f}, recovered={recovered_kill:.6f}")

    # Step 6: Run the six-criterion MADS structural audit (C0..C5)
    report = audit(model, trajectory=traj)
    print(f"Step 6 | audit verdict: {report.verdict} | {report.table_row()}")
    for mark, (symbol, reason) in report.row.items():
        print(f"Step 6 | {mark} {symbol} {reason}")


if __name__ == "__main__":
    main()
