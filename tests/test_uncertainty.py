"""Tests for Gelman-Rubin split R-hat, bulk ESS, TR-LM MAP polish, and on-device HMC in uncertainty.py."""

from __future__ import annotations

import numpy as np
import pytest

from physicell_mads.browning_data import DaySummary
from physicell_mads.uncertainty import (
    apply_quadratic_shear_map_jax,
    fit_quadratic_shear_map,
    invert_quadratic_shear_map_np,
    run_laplace_and_hmc_uq,
    split_rhat_and_ess,
)


def test_quadratic_shear_transport_map_is_volume_preserving_and_invertible() -> None:
    """Verify Parno-Marzouk damped quadratic shear map has exact constant det(J) and machine-eps inverse."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(123)
    x0 = rng.normal(0.0, 1.0, size=300)
    x1 = rng.normal(0.0, 0.5, size=300)
    x2 = rng.normal(0.0, 0.35, size=300)
    x3 = 0.05 * (x2 / 0.35) ** 2 + rng.normal(0.0, 0.04, size=300)
    x4 = -0.02 * (x2 / 0.35) ** 2 + 0.015 * x1 * x2 + rng.normal(0.0, 0.02, size=300)
    samples = np.stack([x0, x1, x2, x3, x4], axis=1)

    map_np = fit_quadratic_shear_map(samples, ridge=0.15)
    map_j = tuple(jnp.asarray(a, dtype=jnp.float64) for a in map_np)

    jac_fn = jax.jit(jax.jacfwd(lambda u_in: apply_quadratic_shear_map_jax(u_in, map_j)))
    det0 = float(jnp.linalg.det(jac_fn(jnp.zeros((5,), dtype=jnp.float64))))
    assert abs(det0) > 1e-10
    test_pts = rng.normal(0.0, 2.0, size=(10, 5))
    for pt in test_pts:
        det_pt = float(jnp.linalg.det(jac_fn(jnp.asarray(pt, dtype=jnp.float64))))
        assert abs(det_pt - det0) / abs(det0) <= 1e-12

    # Exact forward/inverse roundtrip in both directions
    th_fwd = np.asarray(apply_quadratic_shear_map_jax(jnp.asarray(test_pts, dtype=jnp.float64), map_j))
    u_rt = invert_quadratic_shear_map_np(th_fwd, map_np)
    assert float(np.max(np.abs(u_rt - test_pts))) <= 1e-12

    # Loud NaN refusal
    bad = samples.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fit_quadratic_shear_map(bad)


def test_split_rhat_and_ess_identifies_mixed_vs_unmixed_and_refuses_nan() -> None:
    rng = np.random.default_rng(7)
    well_mixed = rng.normal(0.0, 1.0, size=(8, 120, 5))
    rhat_ok, ess_ok = split_rhat_and_ess(well_mixed)
    assert np.all(rhat_ok < 1.05)
    assert np.all(ess_ok > 400.0)

    # Deliberately unmixed chains shifted apart -> R-hat MUST jump high
    unmixed = well_mixed.copy()
    for c in range(8):
        unmixed[c, :, 0] += 5.0 * c
    rhat_bad, _ = split_rhat_and_ess(unmixed)
    assert rhat_bad[0] > 3.0

    # Loud NaN refusal
    nan_chains = well_mixed.copy()
    nan_chains[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        split_rhat_and_ess(nan_chains)


def test_forward_mode_jvp_grad_matches_checkpointed_reverse_mode_on_batched_spheroid() -> None:
    """Verify forward-mode vmap(jvp) matches checkpointed reverse-mode value_and_grad (use_remat=True)."""
    import jax
    import jax.numpy as jnp

    from physicell_mads.spheroid_2d import (
        Spheroid2DConfig,
        default_spheroid_params,
        pack_unconstrained,
        simulate_spheroid_2d,
        unpack_unconstrained,
    )

    jax.config.update("jax_enable_x64", True)
    cfg = Spheroid2DConfig(nx=21, ny=21, n_base=8, dt_macro_min=180.0, n_biofvm_substeps=4, n_mech_substeps=2)
    th0 = pack_unconstrained(default_spheroid_params())
    batch_th = jnp.stack([th0, th0 + 0.15, th0 - 0.15], axis=0)

    def res_fn(th: jax.Array, *, use_remat: bool) -> jax.Array:
        _, obs = simulate_spheroid_2d(
            unpack_unconstrained(th), cfg, r_init_um=172.0, total_days=2.0, use_remat=use_remat
        )
        return jnp.array([obs.r_area_um[-1] / 200.0, obs.phi[-1], obs.eta[-1]])

    eye5 = jnp.eye(5, dtype=jnp.float64)

    def fwd_vg(th: jax.Array):
        primals, tangents = jax.vmap(lambda e: jax.jvp(lambda t: res_fn(t, use_remat=False), (th,), (e,)))(eye5)
        r = primals[0]
        return 0.5 * jnp.sum(r * r), tangents @ r

    def rev_vg(th: jax.Array):
        return jax.value_and_grad(lambda t: 0.5 * jnp.sum(res_fn(t, use_remat=True) ** 2))(th)

    uf, gf = jax.jit(jax.vmap(fwd_vg))(batch_th)
    ur, gr = jax.jit(jax.vmap(rev_vg))(batch_th)
    assert float(jnp.max(jnp.abs(uf - ur))) <= 1e-11
    assert float(jnp.max(jnp.abs(gf - gr))) <= 1e-10


def test_trlm_map_polish_and_affine_dense_hmc_end_to_end() -> None:
    """Option B end-to-end check: damped Gauss-Newton MAP polish + affine dense-mass scan HMC."""
    from physicell_mads.spheroid_2d import (
        Spheroid2DConfig,
        default_spheroid_params,
        pack_unconstrained,
        simulate_spheroid_2d,
    )

    cfg = Spheroid2DConfig(nx=21, ny=21, n_base=8, dt_macro_min=240.0, n_biofvm_substeps=4, n_mech_substeps=2)
    p_true = default_spheroid_params()
    _, obs = simulate_spheroid_2d(p_true, cfg, r_init_um=170.0, total_days=2.0, use_remat=False)
    synthetic_building = (
        DaySummary(
            "test", 5000, 4, 15, float(obs.r_area_um[0]), float(obs.phi[0]), float(obs.eta[0]), 10.0, 0.03, 0.03
        ),
        DaySummary(
            "test", 5000, 5, 15, float(obs.r_area_um[6]), float(obs.phi[6]), float(obs.eta[6]), 10.0, 0.03, 0.03
        ),
        DaySummary(
            "test", 5000, 6, 15, float(obs.r_area_um[-1]), float(obs.phi[-1]), float(obs.eta[-1]), 10.0, 0.03, 0.03
        ),
    )
    th_start = np.asarray(pack_unconstrained(p_true), dtype=np.float64) + np.array([0.4, -0.3, 0.3, -0.2, 0.2])

    rep = run_laplace_and_hmc_uq(
        th_start,
        cfg,
        synthetic_building,
        n_chains=4,
        n_warmup=12,
        n_draws=16,
        n_leapfrog=2,
        n_mh_steps=4,
        polish_map_steps=10,
        target_accept=0.88,
        seed=11,
        strict_finite=True,
    )
    assert rep["map_polish_method"] == "damped_gauss_newton_tr_lm"
    assert rep["grad_engine"] in ("hybrid_tm_hmc_mh_single_scan", "pmap_hybrid_tm_hmc_mh_single_scan")
    assert rep["n_devices_used"] >= 1
    assert rep["transport_map_updates"] >= 1
    assert rep["map_u_final"] <= rep["map_u_init"]
    assert np.isfinite(rep["map_grad_norm"])
    assert rep["non_finite_grad_count"] == 0
    assert rep["warmup_non_finite_grad_count"] == 0
    assert np.isfinite(rep["max_rhat"]) and rep["max_rhat"] >= 1.0
    assert np.isfinite(rep["min_bulk_ess"]) and rep["min_bulk_ess"] > 0.0
    assert len(rep["posterior_theta_draws_sample"]) % 16 == 0
