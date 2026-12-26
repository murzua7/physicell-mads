"""Pure-JAX float64 BioFVM 2D finite-volume reaction-diffusion solver.

Ports ``BioFVM/BioFVM_solvers.cpp:302-452`` (2D locally one-dimensional Thomas tridiagonal
diffusion-decay), ``BioFVM/BioFVM_basic_agent.cpp:134-177,313-348`` (backward-Euler cell
secretion/uptake), and ``BioFVM/BioFVM_microenvironment.cpp:846-1001`` (2nd-order central
gradients) verbatim into differentiable float64 JAX primitives.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

Array = jax.Array


def _check_finite(name: str, x: Array) -> None:
    """Refuse NaN/Inf loudly on eager audit/gate calls."""
    if not bool(jnp.all(jnp.isfinite(x))):
        raise ValueError(f"{name} contains non-finite (NaN or Inf) values")


def thomas_solve_1d(
    sub_diag: Array,
    main_diag: Array,
    sup_diag: Array,
    rhs: Array,
) -> Array:
    """Solve a tridiagonal linear system A x = rhs in float64 using jax.lax.scan.

    Args:
        sub_diag: Shape ``(N - 1,)`` lower diagonal entries ``a_1 .. a_{N-1}``.
        main_diag: Shape ``(N,)`` main diagonal entries ``b_0 .. b_{N-1}`` (strictly positive).
        sup_diag: Shape ``(N - 1,)`` upper diagonal entries ``c_0 .. c_{N-2}``.
        rhs: Shape ``(N,)`` right-hand side vector.

    Returns:
        Solution vector ``x`` of shape ``(N,)``.
    """
    n = rhs.shape[0]
    if n == 1:
        return rhs / main_diag

    # Forward sweep: compute modified upper diagonal c'_i and modified rhs d'_i
    c0 = sup_diag[0] / main_diag[0]
    d0 = rhs[0] / main_diag[0]

    # Pad sup_diag with trailing 0.0 so scan iterates uniformly over i = 1 .. N-1
    sup_padded = jnp.concatenate([sup_diag[1:], jnp.zeros((1,), dtype=rhs.dtype)])

    def fwd_step(carry: tuple[Array, Array], inputs: tuple[Array, Array, Array, Array]):
        c_prev, d_prev = carry
        a_i, b_i, c_i, r_i = inputs
        denom = b_i - a_i * c_prev
        c_new = c_i / denom
        d_new = (r_i - a_i * d_prev) / denom
        return (c_new, d_new), (c_new, d_new)

    _, (c_rest, d_rest) = jax.lax.scan(
        fwd_step,
        (c0, d0),
        (sub_diag, main_diag[1:], sup_padded, rhs[1:]),
    )
    c_prime = jnp.concatenate([c0[None], c_rest[:-1]])  # length N - 1
    d_prime = jnp.concatenate([d0[None], d_rest])  # length N

    # Backward substitution from i = N - 2 down to 0
    x_last = d_prime[-1]

    def bwd_step(x_next: Array, inputs: tuple[Array, Array]):
        c_i, d_i = inputs
        x_i = d_i - c_i * x_next
        return x_i, x_i

    _, x_rev = jax.lax.scan(
        bwd_step,
        x_last,
        (c_prime[::-1], d_prime[:-1][::-1]),
    )
    return jnp.concatenate([x_rev[::-1], x_last[None]])


def _tridiag_coeffs_2d(n: int, dt: Array | float, diffusion: Array | float, decay: Array | float, dx: float):
    """Build exact BioFVM 2D LOD tridiagonal coefficients (BioFVM_solvers.cpp:327-357)."""
    c1 = (dt * diffusion) / (dx * dx)
    c2 = 0.5 * dt * decay
    dtype = jnp.result_type(c1, c2, jnp.float64)
    c1 = jnp.asarray(c1, dtype=dtype)
    c2 = jnp.asarray(c2, dtype=dtype)
    if n == 1:
        main = jnp.full((1,), 1.0 + c2, dtype=dtype)
        empty = jnp.zeros((0,), dtype=dtype)
        return empty, main, empty
    sub = jnp.full((n - 1,), -c1, dtype=dtype)
    sup = jnp.full((n - 1,), -c1, dtype=dtype)
    interior = jnp.full((n,), 1.0 + 2.0 * c1 + c2, dtype=dtype)
    main = interior.at[0].set(1.0 + c1 + c2).at[-1].set(1.0 + c1 + c2)
    return sub, main, sup


def apply_dirichlet_outer_2d(rho: Array, dirichlet_value: Array | float, enabled: bool) -> Array:
    """Apply outer-ring Dirichlet boundary condition in place (BioFVM_microenvironment.cpp:1274)."""
    if not enabled:
        return rho
    val = jnp.asarray(dirichlet_value, dtype=rho.dtype)
    rho = rho.at[0, :].set(val).at[-1, :].set(val)
    rho = rho.at[:, 0].set(val).at[:, -1].set(val)
    return rho


def biofvm_diffusion_decay_step_2d(
    rho: Array,
    *,
    dt: Array | float,
    diffusion: Array | float,
    decay: Array | float,
    dx: float,
    dirichlet_value: Array | float = 0.0,
    dirichlet_enabled: bool = False,
) -> Array:
    """Advance one 2D BioFVM LOD implicit diffusion-decay step on shape ``(Nx, Ny)``.

    Matches ``BioFVM_solvers.cpp:302-452`` verbatim:
    1. Apply outer Dirichlet nodes (if enabled).
    2. Implicit Thomas x-sweep with half decay ``0.5 * dt * decay``.
    3. Apply outer Dirichlet nodes (if enabled).
    4. Implicit Thomas y-sweep with half decay ``0.5 * dt * decay``.
    5. Apply outer Dirichlet nodes (if enabled).
    """
    nx, ny = rho.shape
    sub_x, main_x, sup_x = _tridiag_coeffs_2d(nx, dt, diffusion, decay, dx)
    sub_y, main_y, sup_y = _tridiag_coeffs_2d(ny, dt, diffusion, decay, dx)

    rho = apply_dirichlet_outer_2d(rho, dirichlet_value, dirichlet_enabled)

    # X-sweep across columns (axis 0)
    rho = jax.vmap(lambda col: thomas_solve_1d(sub_x, main_x, sup_x, col), in_axes=1, out_axes=1)(rho)
    rho = apply_dirichlet_outer_2d(rho, dirichlet_value, dirichlet_enabled)

    # Y-sweep across rows (axis 1)
    rho = jax.vmap(lambda row: thomas_solve_1d(sub_y, main_y, sup_y, row), in_axes=0, out_axes=0)(rho)
    rho = apply_dirichlet_outer_2d(rho, dirichlet_value, dirichlet_enabled)
    return rho


def precompute_lod_inv_2d(
    nx: int,
    ny: int,
    *,
    dt: Array | float,
    diffusion: Array | float,
    decay: Array | float,
    dx: float,
) -> tuple[Array, Array]:
    """Precompute exact ``(Nx, Nx)`` and ``(Ny, Ny)`` inverse LOD matrices for fast GPU sweeps.

    Mathematically identical to ``thomas_solve_1d`` (``<= 1e-14`` in float64) while replacing
    sequential ``jax.lax.scan`` sweeps with two fused BLAS matrix multiplications per substep.
    Uses host NumPy when coefficients are static Python floats so ``vmap`` never traces ``inv``.
    """
    if isinstance(dt, (int, float)) and isinstance(diffusion, (int, float)) and isinstance(decay, (int, float)):
        r = float(dt) * float(diffusion) / (dx * dx)
        half_dec = 0.5 * float(dt) * float(decay)

        def _inv_1d(n: int) -> Array:
            if n == 1:
                return jnp.asarray([[1.0 / (1.0 + half_dec)]], dtype=jnp.float64)
            main = np.full((n,), 1.0 + half_dec + 2.0 * r, dtype=np.float64)
            main[0] = 1.0 + half_dec + r
            main[-1] = 1.0 + half_dec + r
            off = np.full((n - 1,), -r, dtype=np.float64)
            mat = np.diag(main) + np.diag(off, k=-1) + np.diag(off, k=1)
            return jnp.asarray(np.linalg.inv(mat), dtype=jnp.float64)

        return _inv_1d(nx), _inv_1d(ny)

    sub_x, main_x, sup_x = _tridiag_coeffs_2d(nx, dt, diffusion, decay, dx)
    sub_y, main_y, sup_y = _tridiag_coeffs_2d(ny, dt, diffusion, decay, dx)
    ax = jnp.diag(main_x) + jnp.diag(sub_x, k=-1) + jnp.diag(sup_x, k=1)
    ay = jnp.diag(main_y) + jnp.diag(sub_y, k=-1) + jnp.diag(sup_y, k=1)
    return jnp.linalg.inv(ax), jnp.linalg.inv(ay)


def biofvm_diffusion_decay_step_fast_2d(
    rho: Array,
    a_x_inv: Array,
    a_y_inv: Array,
    *,
    dirichlet_value: Array | float = 0.0,
    dirichlet_enabled: bool = False,
) -> Array:
    """Fast GPU-fused 2D BioFVM LOD step using precomputed ``(a_x_inv, a_y_inv)``."""
    rho = apply_dirichlet_outer_2d(rho, dirichlet_value, dirichlet_enabled)
    rho = a_x_inv @ rho
    rho = apply_dirichlet_outer_2d(rho, dirichlet_value, dirichlet_enabled)
    rho = rho @ a_y_inv.T
    rho = apply_dirichlet_outer_2d(rho, dirichlet_value, dirichlet_enabled)
    return rho


def bilinear_voxel_weights_2d(
    positions: Array,
    *,
    x_min: float,
    y_min: float,
    dx: float,
    nx: int,
    ny: int,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """Compute smooth bilinear interpolation indices & weights for 2D positions ``(N, 2)``.

    Voxel centers sit at ``x_min + (i + 0.5) * dx`` (matching BioFVM uniform mesh centers).
    Returns four corner index pairs ``(ix0, ix1, iy0, iy1)`` and four non-negative weights
    ``(w00, w10, w01, w11)`` summing identically to ``1.0`` per cell.
    """
    fx = (positions[:, 0] - x_min) / dx - 0.5
    fy = (positions[:, 1] - y_min) / dx - 0.5
    fx_c = jnp.clip(fx, 0.0, float(nx - 1) - 1e-12)
    fy_c = jnp.clip(fy, 0.0, float(ny - 1) - 1e-12)

    ix0 = jnp.floor(jax.lax.stop_gradient(fx_c)).astype(jnp.int32)
    iy0 = jnp.floor(jax.lax.stop_gradient(fy_c)).astype(jnp.int32)
    ix0 = jnp.clip(ix0, 0, max(nx - 2, 0))
    iy0 = jnp.clip(iy0, 0, max(ny - 2, 0))
    ix1 = jnp.minimum(ix0 + 1, nx - 1)
    iy1 = jnp.minimum(iy0 + 1, ny - 1)

    # fx_c is already bounded in [0, nx-1 - 1e-12] and ix0 = floor(stop_grad(fx_c)),
    # so fx_c - ix0 lies strictly in [0, 1] without a 0==0 clip kink at voxel centers!
    tx = fx_c - ix0.astype(positions.dtype)
    ty = fy_c - iy0.astype(positions.dtype)

    w00 = (1.0 - tx) * (1.0 - ty)
    w10 = tx * (1.0 - ty)
    w01 = (1.0 - tx) * ty
    w11 = tx * ty
    return ix0, ix1, iy0, iy1, w00, w10, w01, w11


def sample_field_bilinear_2d(
    rho: Array,
    positions: Array,
    *,
    x_min: float,
    y_min: float,
    dx: float,
) -> Array:
    """Sample a 2D field ``rho (Nx, Ny)`` at continuous positions ``(N, 2)`` differentiably."""
    nx, ny = rho.shape
    ix0, ix1, iy0, iy1, w00, w10, w01, w11 = bilinear_voxel_weights_2d(
        positions, x_min=x_min, y_min=y_min, dx=dx, nx=nx, ny=ny
    )
    return (
        w00 * rho[ix0, iy0]
        + w10 * rho[ix1, iy0]
        + w01 * rho[ix0, iy1]
        + w11 * rho[ix1, iy1]
    )


def cell_secretion_uptake_step_2d(
    rho: Array,
    positions: Array,
    cell_volumes: Array,
    alive_weights: Array,
    secretion_rates: Array,
    saturation_densities: Array,
    uptake_rates: Array,
    *,
    dt: Array | float,
    x_min: float,
    y_min: float,
    dx: float,
    voxel_volume: float,
    bilinear: bool = True,
) -> tuple[Array, Array, Array]:
    """Apply backward-Euler cell secretion and uptake across all active cells on ``(Nx, Ny)``.

    Aggregates effective cell-volume-weighted source ``S_eff`` and sink ``U_eff`` per voxel
    so the update is strictly permutation-invariant and unconditionally non-negative:
        ``rho_new = (rho + S_eff_target) / (1 + S_eff + U_eff)``

    Returns:
        ``(rho_new, net_secretion_mass, net_uptake_mass)`` where masses are integrated over
        ``voxel_volume`` (exact finite-volume conservation accounting).
    """
    nx, ny = rho.shape
    alpha = (dt * alive_weights * cell_volumes) / voxel_volume  # (N,)
    s_term = alpha * secretion_rates
    st_term = s_term * saturation_densities
    u_term = alpha * uptake_rates

    s_grid = jnp.zeros_like(rho)
    st_grid = jnp.zeros_like(rho)
    u_grid = jnp.zeros_like(rho)

    if bilinear:
        ix0, ix1, iy0, iy1, w00, w10, w01, w11 = bilinear_voxel_weights_2d(
            positions, x_min=x_min, y_min=y_min, dx=dx, nx=nx, ny=ny
        )
        for ix, iy, w in ((ix0, iy0, w00), (ix1, iy0, w10), (ix0, iy1, w01), (ix1, iy1, w11)):
            s_grid = s_grid.at[ix, iy].add(w * s_term)
            st_grid = st_grid.at[ix, iy].add(w * st_term)
            u_grid = u_grid.at[ix, iy].add(w * u_term)
    else:
        # Exact nearest-voxel binning for C++ BioFVM parity checks
        ix = jnp.clip(jnp.floor((positions[:, 0] - x_min) / dx).astype(jnp.int32), 0, nx - 1)
        iy = jnp.clip(jnp.floor((positions[:, 1] - y_min) / dx).astype(jnp.int32), 0, ny - 1)
        s_grid = s_grid.at[ix, iy].add(s_term)
        st_grid = st_grid.at[ix, iy].add(st_term)
        u_grid = u_grid.at[ix, iy].add(u_term)

    denom = 1.0 + s_grid + u_grid
    rho_new = (rho + st_grid) / denom

    # Exact backward-Euler flux decomposition:
    # rho_new - rho = (st_grid - s_grid * rho_new) - u_grid * rho_new
    sec_mass = jnp.sum(st_grid - s_grid * rho_new) * voxel_volume
    upt_mass = jnp.sum(u_grid * rho_new) * voxel_volume
    return rho_new, sec_mass, upt_mass


def accumulate_cell_rates_2d(
    shape: tuple[int, int],
    positions: Array,
    cell_volumes: Array,
    alive_weights: Array,
    secretion_rates: Array,
    saturation_densities: Array,
    uptake_rates: Array,
    *,
    dt: Array | float,
    x_min: float,
    y_min: float,
    dx: float,
    voxel_volume: float,
    bilinear: bool = True,
    skip_secretion: bool = False,
    skip_uptake: bool = False,
) -> tuple[Array, Array, Array]:
    """Hoistable cell-to-grid secretion/uptake rate assembly for fixed-position BioFVM substeps.

    Returns ``(s_grid, st_grid, u_grid)`` so a multi-substep BioFVM loop can execute
    ``biofvm_reaction_step_grid_2d`` without repeating scatter-adds or reverse-mode gathers.
    Setting ``skip_secretion=True`` or ``skip_uptake=True`` omits zero-valued scatter-adds.
    """
    nx, ny = shape
    alpha = (dt * alive_weights * cell_volumes) / voxel_volume
    dtype = positions.dtype
    s_grid = jnp.zeros((nx, ny), dtype=dtype)
    st_grid = jnp.zeros((nx, ny), dtype=dtype)
    u_grid = jnp.zeros((nx, ny), dtype=dtype)

    if bilinear:
        ix0, ix1, iy0, iy1, w00, w10, w01, w11 = bilinear_voxel_weights_2d(
            positions, x_min=x_min, y_min=y_min, dx=dx, nx=nx, ny=ny
        )
        corners = ((ix0, iy0, w00), (ix1, iy0, w10), (ix0, iy1, w01), (ix1, iy1, w11))
        if not skip_secretion:
            s_term = alpha * secretion_rates
            st_term = s_term * saturation_densities
            for ix, iy, w in corners:
                s_grid = s_grid.at[ix, iy].add(w * s_term)
                st_grid = st_grid.at[ix, iy].add(w * st_term)
        if not skip_uptake:
            u_term = alpha * uptake_rates
            for ix, iy, w in corners:
                u_grid = u_grid.at[ix, iy].add(w * u_term)
    else:
        ix = jnp.clip(jnp.floor((positions[:, 0] - x_min) / dx).astype(jnp.int32), 0, nx - 1)
        iy = jnp.clip(jnp.floor((positions[:, 1] - y_min) / dx).astype(jnp.int32), 0, ny - 1)
        if not skip_secretion:
            s_term = alpha * secretion_rates
            st_term = s_term * saturation_densities
            s_grid = s_grid.at[ix, iy].add(s_term)
            st_grid = st_grid.at[ix, iy].add(st_term)
        if not skip_uptake:
            u_term = alpha * uptake_rates
            u_grid = u_grid.at[ix, iy].add(u_term)

    return s_grid, st_grid, u_grid


def biofvm_reaction_step_grid_2d(
    rho: Array,
    s_grid: Array,
    st_grid: Array,
    u_grid: Array,
    *,
    voxel_volume: float,
) -> tuple[Array, Array, Array, Array]:
    """Apply pre-assembled backward-Euler cell reaction step and return exact mass-balance residual."""
    denom = 1.0 + s_grid + u_grid
    rho_new = (rho + st_grid) / denom
    sec_mass = jnp.sum(st_grid - s_grid * rho_new) * voxel_volume
    upt_mass = jnp.sum(u_grid * rho_new) * voxel_volume
    delta_mass = jnp.sum(rho_new - rho) * voxel_volume
    # Exact backward-Euler conservation check: delta_mass == sec_mass - upt_mass
    ledger_resid = jnp.abs(delta_mass - (sec_mass - upt_mass)) / jnp.maximum(
        jnp.sum(jnp.abs(rho)) * voxel_volume, 1.0
    )
    return rho_new, sec_mass, upt_mass, ledger_resid


def compute_gradients_2d(rho: Array, dx: float) -> tuple[Array, Array]:
    """Compute 2nd-order central interior & 1st-order boundary gradients (BioFVM_microenvironment.cpp:846)."""
    gx = jnp.zeros_like(rho)
    gy = jnp.zeros_like(rho)
    if rho.shape[0] >= 3:
        gx = gx.at[1:-1, :].set((rho[2:, :] - rho[:-2, :]) / (2.0 * dx))
        gx = gx.at[0, :].set((rho[1, :] - rho[0, :]) / dx)
        gx = gx.at[-1, :].set((rho[-1, :] - rho[-2, :]) / dx)
    elif rho.shape[0] == 2:
        diff = (rho[1, :] - rho[0, :]) / dx
        gx = gx.at[0, :].set(diff).at[1, :].set(diff)

    if rho.shape[1] >= 3:
        gy = gy.at[:, 1:-1].set((rho[:, 2:] - rho[:, :-2]) / (2.0 * dx))
        gy = gy.at[:, 0].set((rho[:, 1] - rho[:, 0]) / dx)
        gy = gy.at[:, -1].set((rho[:, -1] - rho[:, -2]) / dx)
    elif rho.shape[1] == 2:
        diff = (rho[:, 1] - rho[:, 0]) / dx
        gy = gy.at[:, 0].set(diff).at[:, 1].set(diff)

    return gx, gy


def audit_neumann_mass_balance_2d(
    rho_before: Array,
    *,
    dt: float,
    diffusion: float,
    decay: float,
    dx: float,
    voxel_volume: float,
) -> float:
    """Verify exact Tier-0 finite-volume mass balance on a zero-flux Neumann LOD step.

    For zero-flux Neumann BCs, each Thomas sweep satisfies
        ``sum(rho_mid) * (1 + 0.5*dt*decay) == sum(rho_before)``
        ``sum(rho_after) * (1 + 0.5*dt*decay) == sum(rho_mid)``
    Returns the dimensionless relative mass-balance residual
    ``|(mass_after - mass_before) + decay_mass| / max(1.0, |mass_before|)``
    (must be ``<= 1e-13`` in float64) and refuses NaNs.
    """
    _check_finite("rho_before", rho_before)
    nx, ny = rho_before.shape
    sub_x, main_x, sup_x = _tridiag_coeffs_2d(nx, dt, diffusion, decay, dx)
    sub_y, main_y, sup_y = _tridiag_coeffs_2d(ny, dt, diffusion, decay, dx)

    rho_mid = jax.vmap(lambda col: thomas_solve_1d(sub_x, main_x, sup_x, col), in_axes=1, out_axes=1)(
        rho_before
    )
    rho_after = jax.vmap(lambda row: thomas_solve_1d(sub_y, main_y, sup_y, row), in_axes=0, out_axes=0)(
        rho_mid
    )
    _check_finite("rho_after", rho_after)

    c2 = 0.5 * dt * decay
    decay_mass = (c2 * jnp.sum(rho_mid) + c2 * jnp.sum(rho_after)) * voxel_volume
    mass_before = jnp.sum(rho_before) * voxel_volume
    mass_after = jnp.sum(rho_after) * voxel_volume
    scale = jnp.maximum(1.0, jnp.abs(mass_before))
    return float(jnp.abs((mass_after - mass_before) + decay_mass) / scale)
