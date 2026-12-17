"""
b0_core.observation_layer (v3 — Molecular 6D ILR Joint MCMC):
Interpretable experimental nuisance / observation operator:
    O_phi[S](omega) = a * (G_gamma * S)(lambda * omega + delta) + b0 + b1 * omega_norm
Includes Joint Bayesian MCMC over (pi, phi) in 6D ILR coordinates supporting arbitrary
noise+discrepancy covariance Sigma = sigma^2 I + Sigma_delta.
"""

from typing import Dict, Optional, Tuple
import numpy as np
from scipy.optimize import minimize

from .molecular import make_helmert
from .posterior_samplers import ilr_to_simplex, simplex_to_ilr


def apply_observation_layer(
    S: np.ndarray,
    grid: np.ndarray,
    a: float = 1.0,
    delta: float = 0.0,
    lam: float = 1.0,
    gamma: float = 0.0,
    b0: float = 0.0,
    b1: float = 0.0,
) -> np.ndarray:
    """Apply O_phi[S](omega) = a * (G_gamma * S)(lam*(w-w0)+w0+delta) + b0 + b1*w_norm."""
    w0 = 0.5 * (grid[0] + grid[-1])
    half = 0.5 * (grid[-1] - grid[0])
    w_norm = (grid - w0) / half

    S_work = S.copy()
    if gamma > 1.0:
        diff = grid[:, None] - grid[None, :]
        z2 = 0.5 * (diff / gamma) ** 2
        K = np.zeros_like(z2)
        m = z2 < 30.0
        K[m] = np.exp(-z2[m])
        K /= np.maximum(K.sum(axis=1, keepdims=True), 1e-12)
        S_work = np.sum(K * S_work[None, :], axis=1)

    w_eval = w0 + lam * (grid - w0) + delta
    S_interp = np.interp(w_eval, grid, S_work, left=S_work[0], right=S_work[-1])
    return a * S_interp + b0 + b1 * w_norm


def _shift_basis_linear(B: np.ndarray, grid: np.ndarray, delta: float) -> np.ndarray:
    """Shift every column of basis B(omega) to B(omega + delta) via fast linear interpolation."""
    dw = grid[1] - grid[0]
    u = (grid + delta - grid[0]) / dw
    u = np.clip(u, 0.0, len(grid) - 1.000001)
    i0 = u.astype(np.int64)
    frac = (u - i0)[:, None]
    return (1.0 - frac) * B[i0] + frac * B[i0 + 1]


def run_joint_phi_mcmc(
    S_obs_batch: np.ndarray,
    B: np.ndarray,
    grid: np.ndarray,
    alpha: np.ndarray,
    sigma: float,
    Sigma: Optional[np.ndarray] = None,
    n_burn: int = 1000,
    n_steps: int = 2000,
    thin: int = 2,
    seed: int = 555,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Joint Bayesian MCMC marginalizing nuisance parameters phi = (log_a, delta_cm1, b0, b1)
    simultaneously with molecular composition pi in Delta^6 (6D ILR coordinates) under weakly
    informative physical priors:
        log_a ~ N(0, 0.15^2), delta ~ N(0, 25^2), b0 ~ N(0, 0.05^2), b1 ~ N(0, 0.05^2).
    """
    rng = np.random.default_rng(seed)
    N, M = S_obs_batch.shape
    K = len(alpha)
    D = K - 1
    H = make_helmert(K)

    if Sigma is None:
        Sigma_inv = np.eye(M, dtype=np.float64) / (sigma * sigma)
    else:
        Sigma_inv = np.linalg.inv(0.5 * (Sigma + Sigma.T))

    w0 = 0.5 * (grid[0] + grid[-1])
    half = 0.5 * (grid[-1] - grid[0])
    w_norm = (grid - w0) / half
    phi_prior_std = np.array([0.15, 25.0, 0.05, 0.05], dtype=np.float64)

    p0 = alpha / alpha.sum()
    n_keep = n_steps // thin
    pi_samples = np.empty((N, n_keep, K), dtype=np.float64)
    phi_samples = np.empty((N, n_keep, 4), dtype=np.float64)
    chi2_draws = np.empty((N, n_keep), dtype=np.float64)

    def eval_single(z, phi, S_obs):
        if abs(phi[0]) > 0.6 or abs(phi[1]) > 60.0 or abs(phi[2]) > 0.25 or abs(phi[3]) > 0.25:
            return -1e30, 1e6
        logits = H @ z
        m_l = np.max(logits)
        ex = np.exp(logits - m_l)
        s = np.sum(ex)
        pi = ex / s
        log_pi = logits - m_l - np.log(s)
        # Exact ILR Dirichlet log-prior (Jacobian turns alpha-1 -> alpha!)
        lp_pi = float(np.dot(alpha, log_pi))
        lp_phi = float(-0.5 * np.sum((phi / phi_prior_std) ** 2))
        a = np.exp(phi[0])
        B_sh = _shift_basis_linear(B, grid, phi[1])
        S_pred = a * (B_sh @ pi) + phi[2] + phi[3] * w_norm
        res = S_obs - S_pred
        quad = float(res @ Sigma_inv @ res)
        return lp_pi + lp_phi - 0.5 * quad, quad / M

    z_init = simplex_to_ilr(p0, eps=1e-6, H=H)
    for i in range(N):
        S_obs = S_obs_batch[i]

        def neg_lp(x):
            val, _ = eval_single(x[:D], x[D:], S_obs)
            return -val

        x0 = np.concatenate([z_init, np.zeros(4)])
        res_opt = minimize(neg_lp, x0, method="Powell", options={"maxiter": 60, "ftol": 1e-3})
        z = res_opt.x[:D].copy()
        phi = res_opt.x[D:].copy()
        lp, c2 = eval_single(z, phi, S_obs)

        step_z = 0.28
        step_phi = np.array([0.015, 2.5, 0.008, 0.008])
        acc_z = 0
        acc_p = 0
        k_idx = 0
        for st in range(1, n_burn + n_steps + 1):
            z_p = z + rng.normal(0.0, step_z, size=D)
            lp_p, c2_p = eval_single(z_p, phi, S_obs)
            if np.log(rng.uniform()) < (lp_p - lp):
                z, lp, c2 = z_p, lp_p, c2_p
                acc_z += 1
            phi_p = phi + rng.normal(0.0, step_phi)
            lp_p, c2_p = eval_single(z, phi_p, S_obs)
            if np.log(rng.uniform()) < (lp_p - lp):
                phi, lp, c2 = phi_p, lp_p, c2_p
                acc_p += 1

            if st <= n_burn - 200 and st % 100 == 0:
                step_z *= np.exp(0.3 * (acc_z / 100.0 - 0.30))
                step_phi *= np.exp(0.3 * (acc_p / 100.0 - 0.30))
                step_z = float(np.clip(step_z, 0.03, 1.8))
                step_phi = np.clip(step_phi, 1e-4, np.array([0.2, 20.0, 0.1, 0.1]))
                acc_z = 0
                acc_p = 0

            if st > n_burn and (st - n_burn) % thin == 0:
                pi_samples[i, k_idx] = ilr_to_simplex(z, H=H)
                phi_samples[i, k_idx] = [np.exp(phi[0]), phi[1], phi[2], phi[3]]
                chi2_draws[i, k_idx] = c2
                k_idx += 1

    diag = {
        "recovered_phi_median": {
            "a": float(np.median(phi_samples[:, :, 0])),
            "delta_cm1": float(np.median(phi_samples[:, :, 1])),
            "b0": float(np.median(phi_samples[:, :, 2])),
            "b1": float(np.median(phi_samples[:, :, 3])),
        },
        "recovered_phi_iqr": {
            "a": [float(np.percentile(phi_samples[:, :, 0], 25)), float(np.percentile(phi_samples[:, :, 0], 75))],
            "delta_cm1": [float(np.percentile(phi_samples[:, :, 1], 25)), float(np.percentile(phi_samples[:, :, 1], 75))],
        },
        "posterior_predictive_chi2": float(np.mean(chi2_draws)),
    }
    return pi_samples, phi_samples, diag
