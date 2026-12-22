"""Tests for the differentiable 2D Cancer-Immune Ozik (2019) simulator."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from physicell_mads.cancer_immune_2d import (
    CancerImmune2DConfig,
    default_ozik_params,
    pack_ozik_unconstrained,
    simulate_ozik_day14_checkpoint,
    simulate_ozik_immune_phase,
    unpack_ozik_unconstrained,
)

jax.config.update("jax_enable_x64", True)


def test_ozik_pack_unpack_exact_bijection() -> None:
    p0 = default_ozik_params()
    th = pack_ozik_unconstrained(p0)
    p1 = unpack_ozik_unconstrained(th)
    for a, b in zip(p0, p1, strict=True):
        assert abs(float(a) - float(b)) / max(abs(float(a)), 1e-12) < 1e-12


def test_ozik_2d_conservation_signs_and_6d_grad_fd() -> None:
    cfg = CancerImmune2DConfig(
        nx=45,
        ny=45,
        n_tumour=48,
        n_immune=16,
        dt_macro_min=120.0,
        pre_immune_days=1.0,
        immune_days=2.0,
        n_biofvm_substeps=4,
        n_mech_substeps=2,
    )
    st14, statics = simulate_ozik_day14_checkpoint(cfg, seed=0)
    p0 = default_ozik_params()
    th0 = pack_ozik_unconstrained(p0)

    final_st, obs = simulate_ozik_immune_phase(p0, st14, cfg, statics, use_remat=False)

    # Exact Tier-0 tumour & immune lineage conservation and non-negative fields
    assert float(jnp.max(obs.tumour_lineage_residual)) <= 1e-11
    assert float(jnp.max(obs.immune_lineage_residual)) <= 1e-11
    assert float(jnp.min(final_st.o2_grid)) >= 0.0
    assert float(jnp.min(final_st.chem_grid)) >= 0.0
    assert float(jnp.max(final_st.chem_grid)) > 0.0

    # Reverse-mode 6D gradient matches central finite differences under jax.jit
    def day21_live(th: jax.Array) -> jax.Array:
        _, o = simulate_ozik_immune_phase(
            unpack_ozik_unconstrained(th), st14, cfg, statics, use_remat=True
        )
        return o.live_tumour_count[-1]

    val, grad = jax.jit(jax.value_and_grad(day21_live))(th0)
    assert bool(jnp.isfinite(val)) and bool(jnp.all(jnp.isfinite(grad)))

    # Biological sign invariants from Ozik (2019):
    # Higher kill rate (d3) and higher attachment rate (d4) MUST reduce surviving tumour!
    # Higher oncoprotein threshold (d2) and higher immune apoptosis (d1) MUST raise surviving tumour!
    assert float(grad[0]) > 0.0, f"d1 (immune apoptosis) should raise tumour, got {grad[0]}"
    assert float(grad[1]) > 0.0, f"d2 (oncoprotein threshold) should raise tumour, got {grad[1]}"
    assert float(grad[2]) < 0.0, f"d3 (kill rate) should lower tumour, got {grad[2]}"
    assert float(grad[3]) < 0.0, f"d4 (attach rate) should lower tumour, got {grad[3]}"

    eps = 1e-5
    for k in range(6):
        e_k = jnp.zeros_like(th0).at[k].set(eps)
        fd = (float(day21_live(th0 + e_k)) - float(day21_live(th0 - e_k))) / (2.0 * eps)
        ad = float(grad[k])
        assert abs(ad - fd) <= 1e-4 * max(1.0, abs(fd)), f"d{k+1}: AD={ad} vs FD={fd}"

    # jax.vmap over 2 immune parameter vectors
    out_b = jax.jit(jax.vmap(day21_live))(jnp.stack([th0, th0 + 0.2]))
    assert out_b.shape == (2,)
    assert bool(jnp.all(jnp.isfinite(out_b)))
