"""Mandatory JAX tracing, gradient, NaN-refusal, and conservation tests for Phase 1 & 2 ablations."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physicell_mads.ablations.confinement import (
    _ozik_step_configurable,
    apply_poststep_corrector,
    init_neural_tier3_weights,
    init_poststep_corrector_weights,
    score_unconstrained_spheroid_rmse,
    simulate_spheroid_neural_tier3,
    simulate_spheroid_unlocked_temp,
)
from physicell_mads.ablations.control_and_stress import (
    _simulate_ozik_escaped,
    project_mean_budget_sigmoid,
    simulate_ozik_dynamic_schedule,
)
from physicell_mads.ablations.speed_and_baselines import (
    _init_gru_weights,
    _init_neural_ode_weights,
    _SingleCMAES,
    simulate_gru_trajectory,
    simulate_neural_ode_trajectory,
    simulate_ozik_hard_threshold,
    simulate_spheroid_hard_threshold,
)
from physicell_mads.browning_data import DaySummary
from physicell_mads.cancer_immune_2d import (
    CancerImmune2DConfig,
    default_ozik_params,
    hard_evasion_ozik_params,
    make_ozik_initial_state,
    simulate_ozik_immune_phase,
)
from physicell_mads.spheroid_2d import (
    Spheroid2DConfig,
    default_spheroid_params,
    simulate_spheroid_2d,
)

jax.config.update("jax_enable_x64", True)


def _tiny_sph_cfg() -> Spheroid2DConfig:
    return Spheroid2DConfig(
        nx=19, ny=19, dx_um=64.0, n_base=8, dt_macro_min=360.0, n_biofvm_substeps=3, n_mech_substeps=2
    )


def _tiny_oz_cfg() -> CancerImmune2DConfig:
    return CancerImmune2DConfig(
        nx=21,
        ny=21,
        dx_um=40.0,
        n_tumour=32,
        n_immune=10,
        dt_macro_min=360.0,
        pre_immune_days=1.0,
        immune_days=1.5,
        n_biofvm_substeps=2,
        n_mech_substeps=2,
    )


def test_neural_tier3_exact_zero_init_nesting_conservation_and_grad() -> None:
    """Exp C3: zero-init MLP nests frozen physics to <=1e-14 and preserves Tier-0 for non-zero weights."""
    cfg = _tiny_sph_cfg()
    p = default_spheroid_params()
    w0 = init_neural_tier3_weights(seed=0)

    _, obs_ref = simulate_spheroid_2d(p, cfg, r_init_um=160.0, total_days=2.0, use_remat=False)
    _, obs_n0 = simulate_spheroid_neural_tier3(p, w0, cfg, r_init_um=160.0, total_days=2.0, use_remat=False)
    assert float(jnp.max(jnp.abs(obs_ref.r_area_um - obs_n0.r_area_um))) <= 1e-13
    assert float(jnp.max(jnp.abs(obs_ref.phi - obs_n0.phi))) <= 1e-13
    assert float(jnp.max(jnp.abs(obs_ref.eta - obs_n0.eta))) <= 1e-13

    # Perturbed non-zero weights MUST still obey exact Tier-0 conservation & 0 <= eta <= phi < 1!
    w1 = {**w0, "w3": jnp.full_like(w0["w3"], 0.4), "b3": jnp.asarray([0.2, -0.3], dtype=jnp.float64)}
    _, obs_n1 = simulate_spheroid_neural_tier3(p, w1, cfg, r_init_um=160.0, total_days=2.0, use_remat=False)
    assert float(jnp.max(obs_n1.rel_lineage_residual)) <= 1e-14
    assert float(jnp.max(obs_n1.o2_ledger_residual)) <= 1e-14
    assert bool(jnp.all((obs_n1.eta >= -1e-12) & (obs_n1.eta <= obs_n1.phi + 1e-12) & (obs_n1.phi < 1.0)))

    # Reverse-mode grad at zero-init boundary must be finite & non-NaN!
    def loss_w(mw):
        _, ob = simulate_spheroid_neural_tier3(p, mw, cfg, r_init_um=160.0, total_days=1.5, use_remat=True)
        return jnp.mean(ob.r_area_um / 350.0)

    g_w = jax.jit(jax.grad(loss_w))(w0)
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in g_w.values())


def test_unlocked_temp_nests_frozen_and_traces_vmap() -> None:
    """Exp C1: unlocked-temp spheroid nests frozen simulator at defaults and traces under vmap+grad."""
    cfg = _tiny_sph_cfg()
    p = default_spheroid_params()
    _, ob_ref = simulate_spheroid_2d(p, cfg, r_init_um=160.0, total_days=1.5, use_remat=False)
    _, ob_unl = simulate_spheroid_unlocked_temp(
        p,
        jnp.asarray(cfg.tau_o2_mmhg, dtype=jnp.float64),
        jnp.asarray(0.025, dtype=jnp.float64),
        cfg,
        r_init_um=160.0,
        total_days=1.5,
        use_remat=False,
    )
    assert float(jnp.max(jnp.abs(ob_ref.r_area_um - ob_unl.r_area_um))) <= 1e-13

    def loss_tau(tau_pair):
        _, ob = simulate_spheroid_unlocked_temp(p, tau_pair[0], tau_pair[1], cfg, 160.0, 1.0, use_remat=True)
        return ob.r_area_um[-1] / 350.0 + ob.phi[-1]

    taus = jnp.asarray([[0.5, 0.025], [1.2, 0.06]], dtype=jnp.float64)
    vals, grads = jax.jit(jax.vmap(jax.value_and_grad(loss_tau)))(taus)
    assert bool(jnp.all(jnp.isfinite(vals))) and bool(jnp.all(jnp.isfinite(grads)))


def test_exp_c2_configurable_ozik_nests_and_detects_mass_leak() -> None:
    """Exp C2: zero leak/slack reproduces frozen Ozik <=1e-14; non-zero leak visibly breaks Tier-0."""
    cfg = _tiny_oz_cfg()
    st0, statics = make_ozik_initial_state(cfg, seed=0)
    p = hard_evasion_ozik_params()
    _, ob_ref = simulate_ozik_immune_phase(p, st0, cfg, statics, use_remat=False)

    _st_a, ob_a = _ozik_step_configurable(
        st0,
        p,
        cfg,
        statics,
        contact_width_um=jnp.asarray(cfg.contact_width_um, dtype=jnp.float64),
        tau_onco=jnp.asarray(cfg.tau_onco, dtype=jnp.float64),
        leak_rate_per_min=jnp.asarray(0.0, dtype=jnp.float64),
        pinn_slack=jnp.asarray(0.0, dtype=jnp.float64),
    )
    assert abs(float(ob_a.live_tumour_count) - float(ob_ref.live_tumour_count[0])) <= 1e-12
    assert float(ob_a.rel_tumour_lineage_residual) <= 1e-14

    # Non-zero mass leak MUST break Tier-0 tumour lineage ledger loudly!
    _, ob_leak = _ozik_step_configurable(
        st0,
        p,
        cfg,
        statics,
        contact_width_um=jnp.asarray(cfg.contact_width_um, dtype=jnp.float64),
        tau_onco=jnp.asarray(cfg.tau_onco, dtype=jnp.float64),
        leak_rate_per_min=jnp.asarray(5e-4, dtype=jnp.float64),
        pinn_slack=jnp.asarray(0.0, dtype=jnp.float64),
    )
    assert float(ob_leak.rel_tumour_lineage_residual) > 0.05
    assert float(ob_leak.live_tumour_count) < float(ob_a.live_tumour_count)


def test_dynamic_schedule_budget_projection_conservation_and_grad() -> None:
    """Exp D1: budget projection matches target_mean to 1e-13, preserves Tier-0, and has finite grads."""
    logits = jnp.asarray([-2.0, -0.5, 0.0, 0.8, 1.5, 2.2, -1.0, 0.3], dtype=jnp.float64)
    u = project_mean_budget_sigmoid(logits, 0.40)
    assert abs(float(jnp.mean(u)) - 0.40) <= 1e-13
    assert bool(jnp.all((u > 0.0) & (u < 1.0)))

    cfg = _tiny_oz_cfg()
    st0, statics = make_ozik_initial_state(cfg, seed=0)
    p = hard_evasion_ozik_params()

    def obj(z):
        u_b = project_mean_budget_sigmoid(z, 0.40)
        _, ob = simulate_ozik_dynamic_schedule(u_b, p, st0, cfg, statics, use_remat=True)
        return jnp.log1p(ob.live_tumour_count[-1])

    v, g = jax.jit(jax.value_and_grad(obj))(jnp.zeros((6,), dtype=jnp.float64))
    assert bool(jnp.isfinite(v)) and bool(jnp.all(jnp.isfinite(g)))
    _, ob_chk = simulate_ozik_dynamic_schedule(
        jnp.full((6,), 0.40, dtype=jnp.float64), p, st0, cfg, statics, use_remat=False
    )
    assert float(jnp.max(ob_chk.rel_tumour_lineage_residual)) <= 1e-14
    assert float(jnp.max(ob_chk.immune_lineage_residual)) <= 1e-14


def test_reverse_stress_zero_boundary_grad_and_hard_threshold_runs() -> None:
    """Exp D2 & S1: delta=0 boundary gradient is finite; hard-threshold simulators run cleanly."""
    cfg = _tiny_oz_cfg()
    st0, statics = make_ozik_initial_state(cfg, seed=0)
    p = default_ozik_params()

    def esc_obj(d6):
        _, ob = _simulate_ozik_escaped(d6, p, st0, cfg, statics, hard_thresholds=False, use_remat=True)
        return ob.live_tumour_count[-1]

    v0, g0 = jax.jit(jax.value_and_grad(esc_obj))(jnp.zeros((6,), dtype=jnp.float64))
    assert bool(jnp.isfinite(v0)) and bool(jnp.all(jnp.isfinite(g0)))
    assert float(jnp.linalg.norm(g0)) > 0.0

    _, ob_hd = simulate_ozik_hard_threshold(p, st0, cfg, statics, use_remat=False)
    assert bool(jnp.all(jnp.isfinite(ob_hd.live_tumour_count)))

    sph_cfg = _tiny_sph_cfg()
    _, sph_hd = simulate_spheroid_hard_threshold(default_spheroid_params(), sph_cfg, 160.0, 1.0, use_remat=False)
    assert bool(jnp.all(jnp.isfinite(sph_hd.r_area_um)))


def test_blackbox_foils_cmaes_and_nan_refusal() -> None:
    """Exp S2 & F2: Neural ODE, GRU-RNN, CMA-ES, and unconstrained scorer NaN refusal."""
    days = np.array([4.0, 6.0, 8.0, 10.0], dtype=np.float64)
    w_ode = _init_neural_ode_weights(seed=0, hidden=8)
    r_o, p_o, e_o = jax.jit(lambda w: simulate_neural_ode_trajectory(w, 217.0, 0.02, 0.0, 4.0, days))(w_ode)
    assert bool(jnp.all(jnp.isfinite(r_o))) and len(r_o) == 4

    w_gru = _init_gru_weights(seed=0, hidden=8)
    r_g, _p_g, _e_g = jax.jit(lambda w: simulate_gru_trajectory(w, 217.0, 0.02, 0.0, 4.0, days))(w_gru)
    assert bool(jnp.all(jnp.isfinite(r_g))) and len(r_g) == 4

    # Post-step corrector zero-init identity
    w_c1 = init_poststep_corrector_weights(seed=0)
    rc, _pc, _ec = apply_poststep_corrector(w_c1, jnp.asarray(days - 4.0), r_o, p_o, e_o)
    assert float(jnp.max(jnp.abs(rc - r_o))) <= 1e-14

    # CMA-ES decreases a simple quadratic
    cma = _SingleCMAES(np.array([2.0, -1.5, 1.0]), sigma0=0.8, popsize=10, seed=0)
    for _ in range(15):
        xs = cma.ask()
        cma.tell(xs, np.sum(xs**2, axis=1))
    assert cma.best_val < 0.25

    # Scorer MUST refuse NaNs loudly!
    sums = tuple(DaySummary("983b", 5000, int(d), 10, 220.0, 0.4, 0.2, 5.0, 0.02, 0.02) for d in days)
    with pytest.raises(ValueError, match="non-finite"):
        score_unconstrained_spheroid_rmse(
            np.array([220.0, np.nan, 230.0, 240.0]), np.full(4, 0.4), np.full(4, 0.2), sums
        )
    # And counts ordering violations honestly without silently passing them as 0
    bad = score_unconstrained_spheroid_rmse(
        np.full(4, 220.0), np.array([0.4, 1.05, 0.4, 0.4]), np.array([0.5, 0.2, -0.1, 0.2]), sums
    )
    assert bad["ordering_violations"] == 3
