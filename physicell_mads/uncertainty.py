"""Bayesian posterior Uncertainty Quantification (UQ) for physicell-mads spheroid calibration.

Option B (Round 4b) converged Hybrid Transport-Map HMC + MH sampler (pure Building split,
zero Checking looks):
1. Damped Gauss-Newton / trust-region Levenberg-Marquardt (TR-LM) MAP polish on the exact
   standard-error-weighted ``neg_log_post`` reusing the single shared 5-way ``vmap(jvp)`` kernel
   (eliminating both early-stopped first-order Adam bias and redundant ``jacfwd`` compilations),
   yielding the exact local Gauss-Newton / Laplace covariance directly at the mode.
2. Volume-preserving lower-triangular damped quadratic shear Transport-Map (Parno & Marzouk 2018)
   with ``det(dT/du) = const`` identically everywhere (zero Jacobian bias, exact closed-form
   inverse, zero XLA recompilations across warmup map updates). Straightens Browning's 64.6%/39.4%
   quadratic banana curvature into isotropic unit-sphere coordinates ``u ~ N(0, I_5)`` before
   freezing the map permanently for exact target detailed balance during sampling.
3. Exact composite independent-chain Markov kernel ``P = P_TM_MH^K o P_TM_HMC`` inside a pre-compiled
   zero-sync on-device ``jax.lax.scan`` (automatically sharded via ``jax.pmap`` when ``n_devices > 1``):
   each cycle pairs an exact GPU-fused 5-way ``vmap(jvp)`` symplectic velocity Verlet HMC transition
   (verifying finite gradients and Hamiltonian conservation across all visited tails) with ``K``
   primal-only full-SD isotropic Metropolis-Hastings jumps in frozen straightened coordinates (immune
   to local micro-stiffness). Reports Vehtari et al. (2021) split ``R-hat`` and bulk ESS across
   strictly independent chains and enforces loud non-finite refusal across warmup and draws.
"""

from __future__ import annotations

import subprocess
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

from physicell_mads.browning_data import DaySummary
from physicell_mads.spheroid_2d import (
    Spheroid2DConfig,
    simulate_spheroid_2d,
    unpack_unconstrained,
)

jax.config.update("jax_enable_x64", True)


def _gpu_memory_info() -> dict[str, Any]:
    info: dict[str, Any] = {"backend": jax.default_backend(), "devices": [str(d) for d in jax.devices()]}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        info["nvidia_smi_mib"] = out.splitlines()
    except (FileNotFoundError, subprocess.SubprocessError) as exc:
        info["nvidia_smi_mib"] = []
        info["nvidia_smi_note"] = f"unavailable: {type(exc).__name__}"

    peaks = []
    lives = []
    for dev in jax.devices():
        if hasattr(dev, "memory_stats"):
            st = dev.memory_stats()
            if st:
                peaks.append(float(st.get("peak_bytes_in_use", 0)) / (1024**2))
                lives.append(float(st.get("bytes_in_use", 0)) / (1024**2))
    if peaks:
        info["jax_allocator_peak_mib"] = round(max(peaks), 2)
        info["jax_allocator_live_mib"] = round(max(lives), 2)
        if len(peaks) > 1:
            info["jax_allocator_peak_mib_per_device"] = [round(p, 2) for p in peaks]
    return info


def _rank_normal_scores(x_2d: np.ndarray) -> np.ndarray:
    """Blom rank-normalized normal scores (Vehtari et al. 2021, Eq. 14)."""
    ranks = rankdata(x_2d.ravel(), method="average").reshape(x_2d.shape)
    return np.asarray(ndtri((ranks - 0.375) / (float(x_2d.size) + 0.25)), dtype=np.float64)


def _split_rhat_ess_1d(z_2d: np.ndarray) -> tuple[float, float]:
    """Compute split-chain R-hat and uncapped FFT Geyer initial-monotone ESS on shape ``(ms, ns)``."""
    ms, ns = z_2d.shape
    chain_means = np.mean(z_2d, axis=1)
    chain_vars = np.var(z_2d, axis=1, ddof=1)
    w = float(np.mean(chain_vars))
    b = float(ns * np.var(chain_means, ddof=1))
    var_hat = ((ns - 1.0) / ns) * w + (1.0 / ns) * b
    if w <= 1e-18 or var_hat <= 1e-18 or not (np.isfinite(w) and np.isfinite(var_hat)):
        return float(np.inf), 0.0

    rhat_val = float(np.sqrt(max(var_hat / w, 1.0)))

    # Uncapped FFT autocovariance across all lags 0..ns-1 (Vehtari et al. 2021, Eq. 10)
    centered = z_2d - chain_means[:, None]
    n_fft = 1 << (2 * ns - 1).bit_length()
    spec = np.fft.rfft(centered, n=n_fft, axis=1)
    acov = np.fft.irfft(spec * np.conj(spec), n=n_fft, axis=1)[:, :ns] / float(ns)
    mean_acov = np.mean(acov, axis=0) * (float(ns) / float(ns - 1))
    rho = 1.0 - (w - mean_acov) / var_hat
    rho[0] = 1.0

    # Geyer initial-positive + initial-monotone pair sequence over all lags (no hard lag cap)
    p_sum = 0.0
    prev_pair = float("inf")
    for lag in range(0, ns - 1, 2):
        pair = float(rho[lag] + rho[lag + 1])
        if pair <= 0.0:
            break
        pair = min(pair, prev_pair)
        prev_pair = pair
        p_sum += pair
    tau = max(1.0, -1.0 + 2.0 * p_sum)
    ess_val = float((ms * ns) / tau)
    return rhat_val, ess_val


def split_rhat_and_ess(chains: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute Vehtari et al. (2021) rank-normalized bulk+folded split R-hat and uncapped FFT Geyer ESS.

    Strictly refuses non-finite draws (raises ``ValueError``) and fails closed with ``rhat = inf``
    and ``ess = 0.0`` whenever any split chain is frozen (zero within-split variance) or degenerate.
    """
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim != 3 or not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite draws passed to split_rhat_and_ess")
    m, n, d = arr.shape
    if m < 2 or n < 8:
        raise ValueError(f"Need at least 2 chains and 8 draws, got shape {arr.shape}")

    half = n // 2
    split = np.concatenate([arr[:, :half, :], arr[:, half : 2 * half, :]], axis=0)  # (2M, half, D)

    rhat = np.empty((d,), dtype=np.float64)
    ess = np.empty((d,), dtype=np.float64)
    for k in range(d):
        raw_k = split[:, :, k]
        raw_vars = np.var(raw_k, axis=1, ddof=1)
        # Fail closed if any split chain is frozen (0% acceptance) or all draws are constant
        if bool(np.any(raw_vars <= 1e-18)) or float(np.var(raw_k)) <= 1e-18:
            rhat[k] = np.inf
            ess[k] = 0.0
            continue

        z_bulk = _rank_normal_scores(raw_k)
        rhat_bulk, ess_bulk = _split_rhat_ess_1d(z_bulk)

        folded_k = np.abs(raw_k - float(np.median(raw_k)))
        z_fold = _rank_normal_scores(folded_k)
        rhat_fold, ess_fold = _split_rhat_ess_1d(z_fold)

        rhat[k] = max(rhat_bulk, rhat_fold)
        ess[k] = min(ess_bulk, ess_fold)
    return rhat, ess


_SHEAR_R_DAMP: float = 3.5


def make_linear_transport_map(
    mu: np.ndarray, chol: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack an affine map ``T(u) = mu + chol @ u`` into the fixed-shape shear-map tuple."""
    mu_a = np.asarray(mu, dtype=np.float64)
    chol_a = np.asarray(chol, dtype=np.float64)
    d = len(mu_a)
    if not (np.all(np.isfinite(mu_a)) and np.all(np.isfinite(chol_a))):
        raise ValueError("Non-finite mu or chol in make_linear_transport_map")
    return (
        mu_a.copy(),
        chol_a.copy(),
        np.ones((d,), dtype=np.float64),
        np.zeros((d,), dtype=np.float64),
        np.zeros((d, d), dtype=np.float64),
        np.zeros((d, d, d), dtype=np.float64),
    )


def fit_quadratic_shear_map(
    theta_samples: np.ndarray,
    *,
    ridge: float = 0.20,
    r_damp: float = _SHEAR_R_DAMP,
    min_scale: float = 5e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit an exact volume-preserving lower-triangular damped quadratic shear map on ``theta_samples``.

    Orders PCA axes from widest to narrowest, then regresses each narrower coordinate ``w_k`` onto
    a radially damped degree-2 polynomial of earlier straightened coordinates ``u_0..u_{k-1}``.
    Because ``w_k = s_k * u_k + f_k(u_{<k})``, the Jacobian ``dT/du`` is strictly lower-triangular
    with constant determinant ``|det(Q)| * prod(s_k)`` independent of ``u`` (zero log-det-J bias).
    """
    arr = np.asarray(theta_samples, dtype=np.float64)
    if arr.ndim != 2 or not np.all(np.isfinite(arr)):
        raise ValueError("fit_quadratic_shear_map requires finite 2D samples")
    n_obs, d = arr.shape
    if n_obs <= d + 4:
        raise ValueError(f"Need > {d + 4} samples to fit shear map, got {n_obs}")

    mu = np.mean(arr, axis=0)
    x_cent = arr - mu[None, :]
    cov = np.cov(x_cent.T)
    cov = 0.5 * (cov + cov.T)
    ev, q_orth = np.linalg.eigh(cov)
    order = np.argsort(ev)[::-1]
    q_orth = q_orth[:, order]
    w = x_cent @ q_orth

    u_lat = np.zeros_like(w)
    scales = np.ones((d,), dtype=np.float64)
    c0 = np.zeros((d,), dtype=np.float64)
    lin = np.zeros((d, d), dtype=np.float64)
    qmat = np.zeros((d, d, d), dtype=np.float64)

    scales[0] = max(float(np.std(w[:, 0], ddof=1)), min_scale)
    u_lat[:, 0] = w[:, 0] / scales[0]

    for k in range(1, d):
        s_prev = u_lat[:, :k]
        r2 = np.sum(s_prev * s_prev, axis=1, keepdims=True)
        damp = 1.0 / np.sqrt(1.0 + r2 / (r_damp * r_damp))
        pairs = [(i, j) for i in range(k) for j in range(i, k)]
        q_feats = np.stack([s_prev[:, i] * s_prev[:, j] * damp[:, 0] for i, j in pairs], axis=1)
        phi = np.concatenate([np.ones((n_obs, 1), dtype=np.float64), s_prev, q_feats], axis=1)
        reg = ridge * np.eye(phi.shape[1], dtype=np.float64)
        reg[0, 0] = 0.0
        beta = np.linalg.solve(phi.T @ phi + reg, phi.T @ w[:, k])
        resid = w[:, k] - phi @ beta
        scales[k] = max(float(np.std(resid, ddof=1)), min_scale)
        u_lat[:, k] = resid / scales[k]
        c0[k] = float(beta[0])
        lin[k, :k] = beta[1 : 1 + k]
        for idx, (i, j) in enumerate(pairs):
            val = float(beta[1 + k + idx])
            if i == j:
                qmat[k, i, i] = val
            else:
                qmat[k, i, j] = 0.5 * val
                qmat[k, j, i] = 0.5 * val

    return mu, q_orth, scales, c0, lin, qmat


def apply_quadratic_shear_map_jax(
    u: jax.Array,
    map_params: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    r_damp: float = _SHEAR_R_DAMP,
) -> jax.Array:
    """Apply fixed-shape volume-preserving quadratic shear map ``T(u) -> theta`` in JAX."""
    mu, q_mat, scales, c0, lin, qmat = map_params
    d = u.shape[-1]
    w_cols = [scales[0] * u[..., 0]]
    inv_r2 = 1.0 / (r_damp * r_damp)
    for k in range(1, d):
        s_prev = u[..., :k]
        r2 = jnp.sum(s_prev * s_prev, axis=-1)
        inv_d = jax.lax.rsqrt(1.0 + r2 * inv_r2)
        qs = jnp.einsum("...i,ij->...j", s_prev, qmat[k, :k, :k])
        quad_val = jnp.sum(s_prev * qs, axis=-1) * inv_d
        lin_val = jnp.einsum("...i,i->...", s_prev, lin[k, :k])
        w_cols.append(scales[k] * u[..., k] + c0[k] + lin_val + quad_val)
    w = jnp.stack(w_cols, axis=-1)
    return mu + jnp.einsum("ij,...j->...i", q_mat, w)


def invert_quadratic_shear_map_np(
    theta: np.ndarray,
    map_params: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    r_damp: float = _SHEAR_R_DAMP,
) -> np.ndarray:
    """Exact closed-form inverse ``T^{-1}(theta) -> u`` in NumPy FP64."""
    mu, q_mat, scales, c0, lin, qmat = map_params
    th = np.asarray(theta, dtype=np.float64)
    if not np.all(np.isfinite(th)):
        raise ValueError("Non-finite theta passed to invert_quadratic_shear_map_np")
    # Solve q_mat @ w = (th - mu) cleanly (handles both orthogonal Q and general chol)
    diff = th - mu
    w = np.linalg.solve(q_mat, diff.T).T
    d = th.shape[-1]
    u = np.zeros_like(w)
    u[..., 0] = w[..., 0] / scales[0]
    inv_r2 = 1.0 / (r_damp * r_damp)
    for k in range(1, d):
        s_prev = u[..., :k]
        r2 = np.sum(s_prev * s_prev, axis=-1)
        inv_d = 1.0 / np.sqrt(1.0 + r2 * inv_r2)
        qs = s_prev @ qmat[k, :k, :k]
        quad_val = np.sum(s_prev * qs, axis=-1) * inv_d
        lin_val = s_prev @ lin[k, :k]
        u[..., k] = (w[..., k] - (c0[k] + lin_val + quad_val)) / scales[k]
    return u


def _validate_building_summary(building_summary: tuple[DaySummary, ...]) -> None:
    if len(building_summary) < 2:
        raise ValueError("Need at least 2 DaySummary records for UQ")
    for s in building_summary:
        vals = (s.day, s.mean_r_um, s.std_r_um, s.mean_phi, s.std_phi, s.mean_eta, s.std_eta)
        if not np.all(np.isfinite(vals)):
            raise ValueError(f"Non-finite DaySummary value in building_summary: {s}")


def run_laplace_and_hmc_uq(
    theta_map: np.ndarray,
    cfg: Spheroid2DConfig,
    building_summary: tuple[DaySummary, ...],
    *,
    n_chains: int = 24,
    n_warmup: int = 48,
    n_draws: int = 110,
    n_leapfrog: int = 2,
    n_mh_steps: int = 64,
    prior_sd: float = 2.0,
    polish_map_steps: int = 50,
    target_accept: float = 0.92,
    target_mh_accept: float = 0.30,
    seed: int = 2026,
    strict_finite: bool = True,
) -> dict[str, Any]:
    """Compute TR-LM MAP + Laplace covariance + Hybrid Transport-Map HMC+MH on Building."""
    th_init = np.asarray(theta_map, dtype=np.float64)
    if not np.all(np.isfinite(th_init)):
        raise ValueError("Non-finite theta_map passed to run_laplace_and_hmc_uq")
    _validate_building_summary(building_summary)

    d_dim = len(th_init)
    days = np.array([float(s.day) for s in building_summary], dtype=np.float64)
    t_init = float(days[0])
    total_days = float(days[-1] - t_init)
    step_idx = jnp.asarray(
        np.rint((days - t_init) * 24.0 * 60.0 / cfg.dt_macro_min).astype(np.int32), dtype=jnp.int32
    )
    r_init = float(building_summary[0].mean_r_um)
    init_phi = float(building_summary[0].mean_phi)
    init_eta = float(building_summary[0].mean_eta)

    obs_r = jnp.asarray([s.mean_r_um for s in building_summary], dtype=jnp.float64)
    obs_phi = jnp.asarray([s.mean_phi for s in building_summary], dtype=jnp.float64)
    obs_eta = jnp.asarray([s.mean_eta for s in building_summary], dtype=jnp.float64)

    se_r = jnp.asarray([max(s.std_r_um / np.sqrt(max(s.n, 1)), 6.0) for s in building_summary], dtype=jnp.float64)
    se_phi = jnp.asarray([max(s.std_phi / np.sqrt(max(s.n, 1)), 0.025) for s in building_summary], dtype=jnp.float64)
    se_eta = jnp.asarray([max(s.std_eta / np.sqrt(max(s.n, 1)), 0.025) for s in building_summary], dtype=jnp.float64)

    def _predict_flat(theta: jax.Array, *, use_remat: bool = False) -> jax.Array:
        _, obs = simulate_spheroid_2d(
            unpack_unconstrained(theta),
            cfg,
            r_init_um=r_init,
            total_days=total_days,
            init_phi=init_phi,
            init_eta=init_eta,
            use_remat=use_remat,
        )
        res_r = (obs.r_area_um[step_idx] - obs_r) / se_r
        res_phi = (obs.phi[step_idx] - obs_phi) / se_phi
        res_eta = (obs.eta[step_idx] - obs_eta) / se_eta
        return jnp.concatenate([res_r, res_phi, res_eta])

    eye_d = jnp.eye(d_dim, dtype=jnp.float64)
    inv_prior_var = 1.0 / (prior_sd**2)

    def _u_grad_jac_fwd(th: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        # Single 5-way JVP returns primal residual, exact gradient, AND exact Gauss-Newton Jacobian
        def f_res(th_in: jax.Array) -> jax.Array:
            return _predict_flat(th_in, use_remat=False)

        primals, tangents = jax.vmap(lambda e: jax.jvp(f_res, (th,), (e,)))(eye_d)
        res = primals[0]
        j_res = tangents.T
        u_val = 0.5 * jnp.sum(res * res) + 0.5 * inv_prior_var * jnp.sum(th * th)
        g_th = j_res.T @ res + inv_prior_var * th
        return u_val, g_th, j_res

    def _u_only_fwd(
        z: jax.Array, map_params: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
    ) -> jax.Array:
        # Primal-only potential U(T(z)) for fast isotropic Metropolis-Hastings jumps in straightened coords
        th_in = apply_quadratic_shear_map_jax(z, map_params)
        res = _predict_flat(th_in, use_remat=False)
        return 0.5 * jnp.sum(res * res) + 0.5 * inv_prior_var * jnp.sum(th_in * th_in)

    def _u_and_grad_fwd(
        z: jax.Array, map_params: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        # GPU-fused 5-way JVP through exact volume-preserving quadratic shear transport map T(z) -> theta
        # Because |det(dT/dz)| = const identically, zero log-det-J term enters the potential U(T(z))!
        def f_res_and_th(z_in: jax.Array) -> tuple[jax.Array, jax.Array]:
            th_in = apply_quadratic_shear_map_jax(z_in, map_params)
            return _predict_flat(th_in, use_remat=False), th_in

        (primals_res, primals_th), (tangents_res, tangents_th) = jax.vmap(
            lambda e: jax.jvp(f_res_and_th, (z,), (e,))
        )(eye_d)
        res = primals_res[0]
        th = primals_th[0]
        j_res_z = tangents_res.T
        j_th_z = tangents_th.T
        u_val = 0.5 * jnp.sum(res * res) + 0.5 * inv_prior_var * jnp.sum(th * th)
        g_z = j_res_z.T @ res + j_th_z.T @ (inv_prior_var * th)
        return u_val, g_z

    # 0. Exact Damped Gauss-Newton / TR-LM MAP polish reusing the already-computed Jacobian!
    ugj_single = jax.jit(_u_grad_jac_fwd)
    t_pol0 = time.perf_counter()
    th_np = th_init.copy()
    u_j, g_j, jac_j = ugj_single(jnp.asarray(th_np, dtype=jnp.float64))
    jax.block_until_ready((u_j, g_j, jac_j))
    u_cur_map = float(u_j)
    g_cur_map = np.asarray(g_j, dtype=np.float64)
    jac = np.asarray(jac_j, dtype=np.float64)
    if not (np.isfinite(u_cur_map) and np.all(np.isfinite(g_cur_map)) and np.all(np.isfinite(jac))):
        raise ValueError("Non-finite initial value/gradient/Jacobian in neg_log_post MAP polish")

    u_init_map = u_cur_map
    map_steps_taken = 0
    if polish_map_steps > 0:
        lam = 1e-2
        tiny_steps = 0
        for step_i in range(polish_map_steps):
            map_steps_taken = step_i + 1
            active = ~(((th_np <= -6.95) & (g_cur_map > 0.0)) | ((th_np >= 6.95) & (g_cur_map < 0.0)))
            j_act = jac * active[None, :]
            g_act = g_cur_map * active
            if float(np.max(np.abs(g_act))) < 1e-4:
                break
            h_gn = j_act.T @ j_act + inv_prior_var * np.diag(active.astype(np.float64))
            diag_scale = np.maximum(np.diag(h_gn), 1e-3)
            damp = lam * np.diag(diag_scale) + 1e-5 * np.eye(d_dim)
            delta = -np.linalg.solve(h_gn + damp, g_act)
            delta = np.clip(delta * active, -0.8, 0.8)
            th_cand = np.clip(th_np + delta, -7.0, 7.0)

            uc_j, gc_j, jc_j = ugj_single(jnp.asarray(th_cand, dtype=jnp.float64))
            u_cand = float(uc_j)
            g_cand = np.asarray(gc_j, dtype=np.float64)
            j_cand = np.asarray(jc_j, dtype=np.float64)
            cand_ok = np.isfinite(u_cand) and np.all(np.isfinite(g_cand)) and np.all(np.isfinite(j_cand))
            if cand_ok and u_cand < u_cur_map:
                rel_impr = (u_cur_map - u_cand) / max(abs(u_cur_map), 1.0)
                th_np = th_cand
                u_cur_map = u_cand
                g_cur_map = g_cand
                jac = j_cand
                lam = max(lam / 3.0, 1e-6)
                tiny_steps = tiny_steps + 1 if rel_impr < 1e-7 else 0
                if tiny_steps >= 3:
                    break
            else:
                lam = min(lam * 4.0, 1e5)
                if lam >= 1e5:
                    break

    polish_s = time.perf_counter() - t_pol0
    theta_map_np = th_np.copy()
    map_grad_norm = float(np.linalg.norm(g_cur_map))

    # 1. Exact Gauss-Newton Laplace precision already in memory at converged MAP (zero extra compile!)
    t_jac0 = time.perf_counter()
    if not np.all(np.isfinite(jac)):
        raise ValueError("Non-finite Jacobian at MAP in run_laplace_and_hmc_uq")
    prec = jac.T @ jac + inv_prior_var * np.eye(d_dim)
    cov = np.linalg.inv(prec)
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-8)
    chol = eigvecs @ np.diag(np.sqrt(eigvals))
    jac_s = time.perf_counter() - t_jac0
    print(
        f"MAP_AND_LAPLACE_OK polish_s={polish_s:.2f} steps={map_steps_taken} "
        f"u={u_init_map:.3f}->{u_cur_map:.3f} g_norm={map_grad_norm:.3e} jac_s={jac_s:.3f}",
        flush=True,
    )

    # 2. Compiled Hybrid Transport-Map HMC + Primal TM-MH transition (exact composite kernel!)
    # Automatically shards independent chains across all visible GPUs via jax.pmap when n_devices > 1!
    vmap_vg = jax.vmap(_u_and_grad_fwd, in_axes=(0, None))
    vmap_u = jax.vmap(_u_only_fwd, in_axes=(0, None))
    n_lf_fixed = max(int(n_leapfrog), 2)
    n_mh_fixed = max(int(n_mh_steps), 0)
    n_dev_avail = jax.local_device_count()
    use_pmap = (n_dev_avail > 1) and (n_chains % n_dev_avail == 0)
    n_dev_used = n_dev_avail if use_pmap else 1
    n_local_chains = n_chains // n_dev_used

    def _hybrid_cycle_local(
        z0: jax.Array,
        u0: jax.Array,
        g0: jax.Array,
        key: jax.Array,
        step_size: jax.Array,
        mh_sigma: jax.Array,
        map_params: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ):
        k_hmc, k_mh = jax.random.split(key, 2)
        k_p, k_u, k_j = jax.random.split(k_hmc, 3)
        p0 = jax.random.normal(k_p, shape=z0.shape, dtype=jnp.float64)
        u_rand = jax.random.uniform(k_u, shape=(z0.shape[0],), minval=1e-15, maxval=1.0, dtype=jnp.float64)
        # Per-step jitter (+-15%) eliminates harmonic periodicities across all modes at fixed L
        eps_eff = step_size * jax.random.uniform(k_j, shape=(), minval=0.85, maxval=1.15, dtype=jnp.float64)
        kin0 = 0.5 * jnp.sum(p0 * p0, axis=1)
        p_half = p0 - 0.5 * eps_eff * g0
        lf_indices = jnp.arange(n_lf_fixed, dtype=jnp.int32)

        def lf_body(carry, idx):
            z_c, p_c, _, _ = carry
            z_n = z_c + eps_eff * p_c
            u_n, g_n = vmap_vg(z_n, map_params)
            p_scale = jnp.where(idx == (n_lf_fixed - 1), 0.5 * eps_eff, eps_eff)
            p_n = p_c - p_scale * g_n
            return (z_n, p_n, u_n, g_n), None

        (z_prop, p_prop, u_prop, g_prop), _ = jax.lax.scan(lf_body, (z0, p_half, u0, g0), lf_indices)

        kin_prop = 0.5 * jnp.sum(p_prop * p_prop, axis=1)
        d_h = (u_prop + kin_prop) - (u0 + kin0)
        finite_grad = (
            jnp.isfinite(u_prop)
            & jnp.all(jnp.isfinite(g_prop), axis=1)
            & jnp.all(jnp.isfinite(z_prop), axis=1)
        )
        is_finite = finite_grad & jnp.isfinite(d_h)
        diverged = (~is_finite) | (jnp.abs(d_h) > 500.0)
        safe_dh = jnp.where(is_finite, d_h, 1e6)
        log_acc = jnp.where(is_finite, jnp.minimum(0.0, -safe_dh), -jnp.inf)
        accept = jnp.log(u_rand) < log_acc
        z_mid = jnp.where(accept[:, None], z_prop, z0)
        u_mid = jnp.where(accept, u_prop, u0)
        g_mid = jnp.where(accept[:, None], g_prop, g0)
        acc_hmc = jnp.where(is_finite, jnp.exp(log_acc), 0.0)
        nan_total = (~finite_grad).astype(jnp.int32)

        if n_mh_fixed > 0:
            mh_keys = jax.random.split(k_mh, n_mh_fixed)
            mh_indices = jnp.arange(n_mh_fixed, dtype=jnp.int32)

            def mh_body(carry, step_in):
                zc, uc = carry
                km, m_idx = step_in
                kn, ku, ka = jax.random.split(km, 3)
                # 3/4 steps: full-5D isotropic jump (optimal core mixing); every 4th step: 1D random-axis
                # long-tail jump (2.5 * mh_sigma) sliding along the straightened quadratic ridge!
                # Both proposals are strictly symmetric -> exact Metropolis detailed balance!
                is_1d = (m_idx % 4) == 3
                iso_delta = mh_sigma * jax.random.normal(kn, shape=zc.shape, dtype=jnp.float64)
                ax = jax.random.randint(ka, shape=(zc.shape[0],), minval=0, maxval=d_dim)
                ax_mask = jax.nn.one_hot(ax, d_dim, dtype=jnp.float64)
                z_1d = jax.random.normal(kn, shape=(zc.shape[0], 1), dtype=jnp.float64)
                tail_delta = (2.5 * mh_sigma) * z_1d * ax_mask
                delta = jnp.where(is_1d, tail_delta, iso_delta)
                zp = zc + delta
                ur = jax.random.uniform(ku, shape=(zc.shape[0],), minval=1e-15, maxval=1.0, dtype=jnp.float64)
                up = vmap_u(zp, map_params)
                ok_u = jnp.isfinite(up) & jnp.all(jnp.isfinite(zp), axis=1)
                du = jnp.where(ok_u, up - uc, 1e6)
                la = jnp.where(ok_u, jnp.minimum(0.0, -du), -jnp.inf)
                acc_m = jnp.log(ur) < la
                zn = jnp.where(acc_m[:, None], zp, zc)
                un = jnp.where(acc_m, up, uc)
                ap_m = jnp.where(ok_u, jnp.exp(la), 0.0)
                return (zn, un), (jnp.mean(ap_m), jnp.sum((~ok_u).astype(jnp.int32)))

            (z_next, _), (mh_acc_seq, mh_nan_seq) = jax.lax.scan(mh_body, (z_mid, u_mid), (mh_keys, mh_indices))
            # Refresh exact (u_next, g_next) at post-MH state for next cycle's HMC transition
            u_next, g_next = vmap_vg(z_next, map_params)
            ok_ref = jnp.isfinite(u_next) & jnp.all(jnp.isfinite(g_next), axis=1)
            acc_mh_mean = jnp.mean(mh_acc_seq)
            nan_count = jnp.sum(nan_total) + jnp.sum(mh_nan_seq) + jnp.sum((~ok_ref).astype(jnp.int32))
        else:
            z_next, u_next, g_next = z_mid, u_mid, g_mid
            acc_mh_mean = jnp.asarray(0.0, dtype=jnp.float64)
            nan_count = jnp.sum(nan_total)

        return z_next, u_next, g_next, jnp.mean(acc_hmc), acc_mh_mean, jnp.sum(diverged), nan_count

    def _sample_draws_local(
        z0: jax.Array,
        u0: jax.Array,
        g0: jax.Array,
        keys: jax.Array,
        step_size: jax.Array,
        mh_sigma: jax.Array,
        map_params: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ):
        def draw_body(carry, k_i):
            z_c, u_c, g_c = carry
            z_n, u_n, g_n, acc_h, acc_m, div, nan_c = _hybrid_cycle_local(
                z_c, u_c, g_c, k_i, step_size, mh_sigma, map_params
            )
            return (z_n, u_n, g_n), (z_n, acc_h, acc_m, div, nan_c)

        _, (z_seq, acc_h_seq, acc_m_seq, div_seq, nan_seq) = jax.lax.scan(draw_body, (z0, u0, g0), keys)
        return z_seq, acc_h_seq, acc_m_seq, div_seq, nan_seq

    if use_pmap:
        eval_vg_fn = jax.pmap(vmap_vg, in_axes=(0, None))
        hmc_step_fn = jax.pmap(_hybrid_cycle_local, in_axes=(0, 0, 0, 0, None, None, None))
        sample_draws_fn = jax.pmap(_sample_draws_local, in_axes=(0, 0, 0, 0, None, None, None))
    else:
        eval_vg_fn = jax.jit(vmap_vg)
        hmc_step_fn = jax.jit(_hybrid_cycle_local)
        sample_draws_fn = jax.jit(_sample_draws_local)

    key_root = jax.random.PRNGKey(seed)
    key_init, key_warm, key_draw = jax.random.split(key_root, 3)

    map_np = make_linear_transport_map(theta_map_np, chol)
    map_j = tuple(jnp.asarray(a, dtype=jnp.float64) for a in map_np)
    z_init_flat = 0.35 * jax.random.normal(key_init, shape=(n_chains, d_dim), dtype=jnp.float64)
    z_cur = z_init_flat.reshape((n_dev_used, n_local_chains, d_dim)) if use_pmap else z_init_flat

    # Pre-warm ALL kernels inside compile_s (zero hidden compile in hmc_wall_s!)
    t_cmp0 = time.perf_counter()
    u_cur, g_cur = eval_vg_fn(z_cur, map_j)
    jax.block_until_ready((u_cur, g_cur))
    if not (bool(jnp.all(jnp.isfinite(u_cur))) and bool(jnp.all(jnp.isfinite(g_cur)))):
        raise ValueError("Non-finite initial potential/gradient in run_laplace_and_hmc_uq")

    warm_keys = jax.random.split(key_warm, max(n_warmup, 1))
    if use_pmap:
        dev_roots = jax.random.split(key_draw, n_dev_used)
        draw_keys = jax.vmap(lambda k: jax.random.split(k, n_draws))(dev_roots)
    else:
        draw_keys = jax.random.split(key_draw, n_draws)

    eps_init = 0.10
    mh_sig_init = 0.60
    k_warm_0 = jax.random.split(warm_keys[0], n_dev_used) if use_pmap else warm_keys[0]
    z_t, u_t, g_t, _, _, _, _ = hmc_step_fn(
        z_cur,
        u_cur,
        g_cur,
        k_warm_0,
        jnp.asarray(eps_init, dtype=jnp.float64),
        jnp.asarray(mh_sig_init, dtype=jnp.float64),
        map_j,
    )
    # Compile exact post-warmup n_draws scan kernel upfront (zero hidden compile in hmc_wall_s!)
    compiled_sample_draws = sample_draws_fn.lower(
        z_cur,
        u_cur,
        g_cur,
        draw_keys,
        jnp.asarray(eps_init, dtype=jnp.float64),
        jnp.asarray(mh_sig_init, dtype=jnp.float64),
        map_j,
    ).compile()
    jax.block_until_ready((z_t, u_t, g_t))
    compile_s = time.perf_counter() - t_cmp0
    print(
        f"HMC_KERNEL_COMPILED compile_s={compile_s:.2f} n_chains={n_chains} "
        f"n_devices={n_dev_used} L={n_lf_fixed} mh_per_cycle={n_mh_fixed}",
        flush=True,
    )

    # 3. Warmup: dual-averaged HMC + Robbins-Monro TM-MH + two-stage quadratic shear transport map
    t_hmc0 = time.perf_counter()
    mu_da = float(np.log(10.0 * eps_init))
    log_eps = float(np.log(eps_init))
    log_eps_bar = log_eps
    h_bar = 0.0
    m_da = 0
    gamma_da = 0.05
    t0_da = 10.0
    kappa_da = 0.75
    mh_sigma = mh_sig_init

    adapt_steps: set[int] = set()
    if n_warmup >= 48:
        adapt_steps = {n_warmup // 4, n_warmup // 2, (3 * n_warmup) // 4}
    elif n_warmup >= 24:
        adapt_steps = {n_warmup // 3, (2 * n_warmup) // 3}
    elif n_warmup >= 12:
        adapt_steps = {n_warmup // 2}

    warmup_th_hist: list[np.ndarray] = []
    window_start = 0
    warmup_div = 0
    warmup_nan_grads = 0
    transport_map_updates = 0

    for w_i in range(n_warmup):
        k_w = jax.random.split(warm_keys[w_i], n_dev_used) if use_pmap else warm_keys[w_i]
        z_cur, u_cur, g_cur, acc_h_w, acc_m_w, div_w, nan_w = hmc_step_fn(
            z_cur,
            u_cur,
            g_cur,
            k_w,
            jnp.asarray(np.exp(log_eps), dtype=jnp.float64),
            jnp.asarray(mh_sigma, dtype=jnp.float64),
            map_j,
        )
        mean_acc = float(jnp.mean(acc_h_w))
        mean_mh_acc = float(jnp.mean(acc_m_w))
        warmup_div += int(jnp.sum(div_w))
        warmup_nan_grads += int(jnp.sum(nan_w))
        z_flat_now = np.asarray(z_cur, dtype=np.float64).reshape(n_chains, d_dim)
        th_flat_now = np.asarray(
            apply_quadratic_shear_map_jax(jnp.asarray(z_flat_now, dtype=jnp.float64), map_j), dtype=np.float64
        )
        warmup_th_hist.append(th_flat_now)

        m_da += 1
        m_step = float(m_da)
        w_h = 1.0 / (m_step + t0_da)
        h_bar = (1.0 - w_h) * h_bar + w_h * (target_accept - mean_acc)
        log_eps = float(np.clip(mu_da - (np.sqrt(m_step) / gamma_da) * h_bar, np.log(0.005), np.log(0.95)))
        m_pow = m_step ** (-kappa_da)
        log_eps_bar = m_pow * log_eps + (1.0 - m_pow) * log_eps_bar
        if n_mh_fixed > 0:
            rm_rate = 0.35 / np.sqrt(m_step + 1.0)
            mh_sigma = float(np.clip(mh_sigma * np.exp(rm_rate * (mean_mh_acc - target_mh_accept)), 0.05, 2.5))

        if (w_i + 1) in adapt_steps:
            # Skip first quarter of current window so transport map sees post-transient banana geometry
            win_len = len(warmup_th_hist) - window_start
            slice_start = window_start + max(0, win_len // 4)
            th_stack = np.concatenate(warmup_th_hist[slice_start:], axis=0)
            if th_stack.shape[0] > d_dim + 4 and np.all(np.isfinite(th_stack)):
                new_map_np = fit_quadratic_shear_map(th_stack, ridge=0.20, r_damp=_SHEAR_R_DAMP)
                z_new_flat = invert_quadratic_shear_map_np(th_flat_now, new_map_np, r_damp=_SHEAR_R_DAMP)
                new_map_j = tuple(jnp.asarray(a, dtype=jnp.float64) for a in new_map_np)
                th_check = np.asarray(
                    apply_quadratic_shear_map_jax(jnp.asarray(z_new_flat, dtype=jnp.float64), new_map_j),
                    dtype=np.float64,
                )
                rt_err = float(np.max(np.abs(th_check - th_flat_now)))
                if rt_err > 1e-9 or not np.all(np.isfinite(z_new_flat)):
                    raise ValueError(f"Quadratic shear transport map roundtrip check failed: err={rt_err:.3e}")
                map_np = new_map_np
                map_j = new_map_j
                z_cur = jnp.asarray(
                    z_new_flat.reshape((n_dev_used, n_local_chains, d_dim)) if use_pmap else z_new_flat,
                    dtype=jnp.float64,
                )
                u_cur, g_cur = eval_vg_fn(z_cur, map_j)
                jax.block_until_ready((u_cur, g_cur))
                if not (bool(jnp.all(jnp.isfinite(u_cur))) and bool(jnp.all(jnp.isfinite(g_cur)))):
                    raise ValueError("Non-finite potential/gradient after quadratic shear transport map update")
                transport_map_updates += 1
                # Reset dual-averaging & MH scale cleanly for straightened coordinates
                window_start = w_i + 1
                m_da = 0
                h_bar = 0.0
                eps_reset = 0.12
                log_eps = float(np.log(eps_reset))
                log_eps_bar = log_eps
                mu_da = float(np.log(10.0 * eps_reset))
                mh_sigma = 0.95
                print(
                    f"TM_HMC_MAP_UPDATED step={w_i + 1}/{n_warmup} scales={np.round(map_np[2], 4).tolist()} "
                    f"rt_err={rt_err:.2e}",
                    flush=True,
                )

        if (w_i + 1) % 6 == 0 or (w_i + 1) == n_warmup:
            print(
                f"HMC_WARMUP {w_i + 1}/{n_warmup} eps={np.exp(log_eps):.4f} "
                f"eps_bar={np.exp(log_eps_bar):.4f} acc_hmc={mean_acc:.3f} "
                f"mh_sig={mh_sigma:.3f} acc_mh={mean_mh_acc:.3f} div={warmup_div} "
                f"elapsed={time.perf_counter() - t_hmc0:.1f}s",
                flush=True,
            )

    # 4. Zero-sync on-device lax.scan draw phase (FROZEN transport map + eps + mh_sigma, exact detailed balance!)
    eps_final = float(np.clip(np.exp(log_eps_bar), 0.005, 0.95))
    z_seq, acc_h_seq, acc_m_seq, div_seq, nan_seq = compiled_sample_draws(
        z_cur,
        u_cur,
        g_cur,
        draw_keys,
        jnp.asarray(eps_final, dtype=jnp.float64),
        jnp.asarray(mh_sigma, dtype=jnp.float64),
        map_j,
    )
    jax.block_until_ready((z_seq, acc_h_seq, acc_m_seq, div_seq, nan_seq))
    hw_active = _gpu_memory_info()
    hmc_wall_s = time.perf_counter() - t_hmc0

    z_seq_np = np.asarray(z_seq, dtype=np.float64)
    if use_pmap:
        # (n_dev, n_draws, n_local, D) -> (n_chains, n_draws, D)
        z_draws = np.transpose(z_seq_np, (0, 2, 1, 3)).reshape(n_chains, n_draws, d_dim)
    else:
        z_draws = np.transpose(z_seq_np, (1, 0, 2))  # (n_chains, n_draws, D)
    acc_rates = np.asarray(acc_h_seq, dtype=np.float64)
    mh_acc_rates = np.asarray(acc_m_seq, dtype=np.float64)
    n_div = int(jnp.sum(div_seq))
    n_nan_grads = int(jnp.sum(nan_seq))
    if strict_finite and (n_nan_grads > 0 or warmup_nan_grads > 0):
        raise ValueError(
            f"Non-finite gradients/potentials encountered during MCMC: draws={n_nan_grads}, warmup={warmup_nan_grads}"
        )

    theta_draws = np.asarray(
        apply_quadratic_shear_map_jax(jnp.asarray(z_draws, dtype=jnp.float64), map_j), dtype=np.float64
    )
    rhat, ess = split_rhat_and_ess(theta_draws)

    flat_th = theta_draws.reshape(-1, d_dim)
    flat_phys = np.asarray(
        jax.jit(jax.vmap(lambda t: jnp.stack(list(unpack_unconstrained(t)))))(
            jnp.asarray(flat_th, dtype=jnp.float64)
        ),
        dtype=jnp.float64,
    )
    param_names = (
        "prolif_rate_per_min",
        "o2_uptake_live_per_min",
        "o2_arrest_gap_mmhg",
        "necrosis_rate_per_min",
        "necrosis_clearance_per_min",
    )
    posterior_summary = {
        name: {
            "p05": float(np.percentile(flat_phys[:, i], 5)),
            "median": float(np.percentile(flat_phys[:, i], 50)),
            "p95": float(np.percentile(flat_phys[:, i], 95)),
            "rhat": float(rhat[i]),
            "bulk_ess": float(ess[i]),
        }
        for i, name in enumerate(param_names)
    }

    # Exact multiple-of-16 subsample (up to 256 draws) avoids remainder-chunk XLA recompiles downstream
    n_sub = min(256, (len(flat_th) // 16) * 16) if len(flat_th) >= 16 else len(flat_th)
    sub_idx = np.linspace(0, len(flat_th) - 1, n_sub, dtype=int)

    return {
        "n_chains": n_chains,
        "n_devices_used": n_dev_used,
        "n_warmup": n_warmup,
        "n_draws_per_chain": n_draws,
        "total_draws": n_chains * n_draws,
        "n_leapfrog": n_lf_fixed,
        "n_mh_steps_per_cycle": n_mh_fixed,
        "grad_engine": "pmap_hybrid_tm_hmc_mh_single_scan" if use_pmap else "hybrid_tm_hmc_mh_single_scan",
        "map_polish_method": "damped_gauss_newton_tr_lm",
        "map_polish_steps": map_steps_taken,
        "map_u_init": round(u_init_map, 4),
        "map_u_final": round(u_cur_map, 4),
        "map_grad_norm": float(map_grad_norm),
        "mass_adaptation": "volume_preserving_quadratic_shear_transport_map",
        "transport_map_updates": transport_map_updates,
        "transport_map_scales": map_np[2].tolist(),
        "target_accept": target_accept,
        "step_size_final": eps_final,
        "mean_accept_prob": float(np.mean(acc_rates)),
        "mh_sigma_final": mh_sigma,
        "mean_mh_accept_prob": float(np.mean(mh_acc_rates)),
        "divergences": n_div,
        "warmup_divergences": warmup_div,
        "non_finite_grad_count": n_nan_grads,
        "warmup_non_finite_grad_count": warmup_nan_grads,
        "max_rhat": float(np.max(rhat)),
        "min_bulk_ess": float(np.min(ess)),
        "theta_map_polished": theta_map_np.tolist(),
        "laplace_std_theta": np.sqrt(np.diag(cov)).tolist(),
        "posterior_params": posterior_summary,
        "posterior_theta_draws_sample": flat_th[sub_idx].tolist(),
        "profiling": {
            "map_polish_s": round(polish_s, 3),
            "jacfwd_s": round(jac_s, 3),
            "hmc_compile_s": round(compile_s, 3),
            "hmc_wall_s": round(hmc_wall_s, 2),
            "sec_per_hmc_step": round(hmc_wall_s / max(n_warmup + n_draws, 1), 3),
            "hardware": hw_active,
        },
    }
