"""Tests for the differentiable 2D off-lattice PhysiCell spheroid simulator."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from physicell_mads.spheroid_2d import (
    Spheroid2DConfig,
    default_spheroid_params,
    make_initial_spheroid_state,
    pack_unconstrained,
    simulate_spheroid_2d,
    unpack_unconstrained,
)

jax.config.update("jax_enable_x64", True)


def test_pack_unpack_exact_bijection() -> None:
    p0 = default_spheroid_params()
    theta = pack_unconstrained(p0)
    p1 = unpack_unconstrained(theta)
    for a, b in zip(p0, p1, strict=True):
        assert abs(float(a) - float(b)) / max(abs(float(a)), 1e-12) < 1e-12


def test_spheroid_2d_conservation_ordering_and_grad_fd() -> None:
    cfg = Spheroid2DConfig(
        nx=25,
        ny=25,
        n_base=32,
        dt_macro_min=180.0,
        n_biofvm_substeps=6,
        n_mech_substeps=2,
    )
    p0 = default_spheroid_params()
    theta0 = pack_unconstrained(p0)

    final_st, obs = simulate_spheroid_2d(p0, cfg, r_init_um=183.0, total_days=2.0, use_remat=False)

    # Exact Tier-0 lineage mass conservation & non-negative fields
    assert float(jnp.max(obs.lineage_residual)) <= 1e-11
    assert float(jnp.min(final_st.o2_grid)) >= 0.0
    assert float(jnp.min(final_st.m_prolif)) >= 0.0
    assert float(jnp.min(final_st.m_arrest)) >= 0.0
    assert float(jnp.min(final_st.m_necr)) >= 0.0

    # Exact Browning (2021) constitutive radial ordering 0 <= eta <= phi < 1 at every step
    phi = np.asarray(obs.phi)
    eta = np.asarray(obs.eta)
    assert np.all(eta >= 0.0)
    assert np.all(phi >= eta - 1e-12)
    assert np.all(phi < 1.0)
    assert float(obs.r_area_um[-1]) > float(obs.r_area_um[0])

    # Reverse-mode jax.jit(jax.grad) matches central finite differences on all 5 parameters
    def scalar_obj(th: jax.Array) -> jax.Array:
        _, o = simulate_spheroid_2d(unpack_unconstrained(th), cfg, r_init_um=183.0, total_days=1.0, use_remat=True)
        return o.r_area_um[-1] / 200.0 + o.phi[-1] + o.eta[-1]

    val, grad = jax.jit(jax.value_and_grad(scalar_obj))(theta0)
    assert bool(jnp.isfinite(val)) and bool(jnp.all(jnp.isfinite(grad)))

    eps = 1e-5
    for k in range(5):
        e_k = jnp.zeros_like(theta0).at[k].set(eps)
        fd = (float(scalar_obj(theta0 + e_k)) - float(scalar_obj(theta0 - e_k))) / (2.0 * eps)
        ad = float(grad[k])
        assert abs(ad - fd) <= 1e-4 * max(1.0, abs(fd)), f"param {k}: AD={ad} vs FD={fd}"

    # jax.vmap over 2 parameter vectors
    batch = jnp.stack([theta0, theta0 + 0.1])
    out_batch = jax.jit(jax.vmap(scalar_obj))(batch)
    assert out_batch.shape == (2,)
    assert bool(jnp.all(jnp.isfinite(out_batch)))


def test_spheroid_2d_zero_growth_no_leaky_budding() -> None:
    """Regression guard: with prolif_rate=0 and no necrosis, dormant daughters stay silent."""
    for v3_flag in (True, False):
        cfg = Spheroid2DConfig(
            nx=25,
            ny=25,
            n_base=32,
            dt_macro_min=180.0,
            n_biofvm_substeps=4,
            n_mech_substeps=2,
            v3_physics=v3_flag,
        )
        _, statics = make_initial_spheroid_state(cfg, 183.0)
        n_init = int(statics["init_mass"])
        p0 = default_spheroid_params()._replace(
            prolif_rate_per_min=jnp.asarray(0.0, dtype=jnp.float64),
            necrosis_rate_per_min=jnp.asarray(0.0, dtype=jnp.float64),
            necrosis_clearance_per_min=jnp.asarray(0.0, dtype=jnp.float64),
        )
        final_st, obs = simulate_spheroid_2d(p0, cfg, r_init_um=183.0, total_days=4.0, use_remat=False)
        daughter_mass = float(
            jnp.sum(
                final_st.m_prolif[n_init:]
                + final_st.m_arrest[n_init:]
                + final_st.m_necr[n_init:]
            )
        )
        assert daughter_mass < 1e-4, f"v3_physics={v3_flag} leaked daughter_mass={daughter_mass}"
        assert abs(float(obs.r_spatial_um[-1]) - 183.0) / 183.0 < 0.06


def test_spheroid_2d_well_oxygenated_small_spheroid_stays_cycling() -> None:
    """Regression guard: well-oxygenated cells above o2_prolif_th do not falsely arrest."""
    cfg = Spheroid2DConfig(
        nx=25,
        ny=25,
        n_base=32,
        dt_macro_min=180.0,
        n_biofvm_substeps=6,
        n_mech_substeps=2,
    )
    p_hi_o2 = default_spheroid_params()._replace(
        o2_uptake_live_per_min=jnp.asarray(1.0, dtype=jnp.float64),
        o2_arrest_gap_mmhg=jnp.asarray(5.0, dtype=jnp.float64),
    )
    _, obs = simulate_spheroid_2d(p_hi_o2, cfg, r_init_um=100.0, total_days=2.0, use_remat=False)
    assert float(obs.min_o2_mmhg[-1]) > 25.0
    assert float(obs.phi[-1]) < 0.05
    assert float(obs.eta[-1]) < 0.01
