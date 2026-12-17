"""
b0_core.metrics (v3 — Molecular-Level Reparameterization):
1. Prior-whitened singular-vector posterior contraction ratio (including analytical reference
   under both diagonal sigma^2 I and general Sigma = sigma^2 I + Sigma_delta).
2. SBC / Rank-PIT histograms, 90% CI empirical coverage, per-mode near-null coverage (Modes 5-6),
   and exact CRPS on molecular fractions pi, TRUE hidden physical observables f_{1-don} and
   Cov(d1, d2), plus <n_HB> and free-OH fraction f_free.
3. 5-95% posterior quantile interval widths & simplex boundary contact rates along physical
   disproportionation Modes A & B (and rare AA / Free walls).
4. Held-out Log-Predictive-Score (LPS) improvement for Joint (R+IR) vs. Raman-only with
   95% paired bootstrap CI (replaces trivial EIG > 0 gate!).
5. Sliced Wasserstein-2 (sW2) and RBF-MMD vs. Exact MCMC + independent-chain MCMC noise floor.
6. Generalized Mahalanobis spectral fit & posterior predictive reduced chi^2.
"""

from typing import Dict, Optional, Tuple
import numpy as np
from scipy.special import logsumexp

from .molecular import V_MODE_A, V_MODE_B, compute_molecular_observables, make_helmert
from .posterior_samplers import simplex_to_ilr


def compute_contraction_ratios(
    samples: np.ndarray,
    prior: Dict[str, np.ndarray],
    svd_info: Dict[str, np.ndarray],
    sigma: float,
    B: Optional[np.ndarray] = None,
    Sigma: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """
    Compute prior-whitened singular-vector posterior contraction ratio along `svd_info["proj_W"]`:
        rho_rms[j] = sqrt( E_i[ Var(c_j | S_i) ] ) / 1.0
    and exact linear-Gaussian analytical reference along each mode direction j.
    """
    p0 = prior["p0"]
    proj_W = svd_info["proj_W"]
    c = np.einsum("jk,nsk->nsj", proj_W, samples - p0[None, None, :])
    post_var = np.var(c, axis=1, ddof=1)
    post_std = np.sqrt(post_var)
    rho_rms = np.sqrt(np.mean(post_var, axis=0))
    rho_med = np.median(post_std, axis=0)
    rho_q25 = np.percentile(post_std, 25, axis=0)
    rho_q75 = np.percentile(post_std, 75, axis=0)

    if B is not None and Sigma is not None:
        Sigma_inv = np.linalg.inv(0.5 * (Sigma + Sigma.T))
        B_t = np.einsum("mk,kj->mj", B, prior["Sigma_p_sqrt"])
        prec = np.eye(B_t.shape[1]) + B_t.T @ Sigma_inv @ B_t
        cov_lin = np.linalg.inv(0.5 * (prec + prec.T))
        Vt = svd_info["Vt"]
        var_lin = np.einsum("ij,jk,ik->i", Vt, cov_lin, Vt)
        linear_ref = np.sqrt(np.maximum(var_lin, 1e-12))
    else:
        linear_ref = 1.0 / np.sqrt(1.0 + (svd_info["s"] / sigma) ** 2)

    return {
        "rho_rms": rho_rms,
        "rho_median": rho_med,
        "rho_q25": rho_q25,
        "rho_q75": rho_q75,
        "linear_gaussian_ref": linear_ref,
        "per_case_std": post_std,
    }


def crps_empirical_per_case(samples_1d: np.ndarray, truth_1d: np.ndarray) -> np.ndarray:
    """Exact empirical CRPS per test case in O(S log S): returns (N,) array."""
    N, S = samples_1d.shape
    term1 = np.mean(np.abs(samples_1d - truth_1d[:, None]), axis=1)
    xs = np.sort(samples_1d, axis=1)
    coef = (2.0 * np.arange(S) - S + 1.0) / (S * S)
    term2 = np.sum(xs * coef[None, :], axis=1)
    return term1 - term2


def compute_mode_quantiles_and_boundary_contact(
    samples: np.ndarray,
    wall_eps: float = 0.002,
) -> Dict[str, float]:
    """
    Compute 5-95% posterior quantile interval widths and simplex boundary contact rates
    along physical disproportionation Mode A (2 DA <-> DDA + Free) & Mode B (2 DAA <-> DDAA + AA),
    as well as on rare boundary classes AA (idx 5) & Free (idx 6).
    """
    # Mode A extent projection (scaled so unit step corresponds to Delta t_A = 1 along v_A):
    # v_A = [0, 0, +1, 0, -2, 0, +1], ||v_A||^2 = 6 -> coordinate t_A_proj = (pi . v_A) / 6
    tA = np.einsum("nsk,k->ns", samples, V_MODE_A) / float(np.dot(V_MODE_A, V_MODE_A))
    tB = np.einsum("nsk,k->ns", samples, V_MODE_B) / float(np.dot(V_MODE_B, V_MODE_B))

    w90_tA = np.percentile(tA, 95.0, axis=1) - np.percentile(tA, 5.0, axis=1)
    w90_tB = np.percentile(tB, 95.0, axis=1) - np.percentile(tB, 5.0, axis=1)

    # Exact distance to lower/upper simplex walls along Mode A & Mode B for each draw
    # Mode A walls: pi_DDA >= 0, pi_Free >= 0 (lower); pi_DA / 2 >= 0 (upper)
    wall_A_lo = np.minimum(samples[:, :, 2], samples[:, :, 6])
    wall_A_hi = 0.5 * samples[:, :, 4]
    # Mode B walls: pi_DDAA >= 0, pi_AA >= 0 (lower); pi_DAA / 2 >= 0 (upper)
    wall_B_lo = np.minimum(samples[:, :, 0], samples[:, :, 5])
    wall_B_hi = 0.5 * samples[:, :, 3]

    # Boundary contact rate: fraction of draws within wall_eps of wall, and fraction of cases whose q05 < wall_eps
    contact_draw_A = float(np.mean((wall_A_lo < wall_eps) | (wall_A_hi < wall_eps)))
    contact_draw_B = float(np.mean((wall_B_lo < wall_eps) | (wall_B_hi < wall_eps)))
    contact_draw_AA = float(np.mean(samples[:, :, 5] < wall_eps))
    contact_draw_Free = float(np.mean(samples[:, :, 6] < wall_eps))

    q05_AA = np.percentile(samples[:, :, 5], 5.0, axis=1)
    q05_Free = np.percentile(samples[:, :, 6], 5.0, axis=1)
    q05_wall_A = np.percentile(np.minimum(wall_A_lo, wall_A_hi), 5.0, axis=1)
    q05_wall_B = np.percentile(np.minimum(wall_B_lo, wall_B_hi), 5.0, axis=1)

    return {
        "wall_eps": float(wall_eps),
        "mode_A_q5_95_width_mean": float(np.mean(w90_tA)),
        "mode_A_q5_95_width_median": float(np.median(w90_tA)),
        "mode_B_q5_95_width_mean": float(np.mean(w90_tB)),
        "mode_B_q5_95_width_median": float(np.median(w90_tB)),
        "mode_A_draw_boundary_contact_rate": contact_draw_A,
        "mode_B_draw_boundary_contact_rate": contact_draw_B,
        "mode_A_case_q05_contact_rate": float(np.mean(q05_wall_A < wall_eps)),
        "mode_B_case_q05_contact_rate": float(np.mean(q05_wall_B < wall_eps)),
        "AA_draw_contact_rate": contact_draw_AA,
        "Free_draw_contact_rate": contact_draw_Free,
        "AA_case_q05_contact_rate": float(np.mean(q05_AA < wall_eps)),
        "Free_case_q05_contact_rate": float(np.mean(q05_Free < wall_eps)),
    }


def compute_calibration_and_crps(
    samples: np.ndarray,
    pi_true: np.ndarray,
    mol_mean_n_hb: np.ndarray,
    true_n_hb: Optional[np.ndarray] = None,
    true_f_1don: Optional[np.ndarray] = None,
    true_cov_d1d2: Optional[np.ndarray] = None,
    true_free_oh: Optional[np.ndarray] = None,
    prior: Optional[Dict[str, np.ndarray]] = None,
    svd_R: Optional[Dict[str, np.ndarray]] = None,
    n_sbc_bins: int = 10,
) -> Dict:
    """
    Compute 90% CI empirical coverage, SBC / Rank-PIT histograms, CRPS (mean & per-case),
    5-95% quantile widths & boundary contact rates on:
      - Molecular fractions pi_0..pi_6
      - TRUE hidden physical observables: f_{1-don} = pi_DAA + pi_DA and Cov(d1, d2) = f_2don - p_d^2
      - Standard observables: <n_HB> and free-OH fraction f_free
      - Prior-whitened modes 1..6 (incl. near-null Modes 5-6 coverage)
    """
    N, S, K = samples.shape
    obs_true = compute_molecular_observables(pi_true, mol_mean_n_hb)
    obs_samp = compute_molecular_observables(samples, mol_mean_n_hb)

    if true_n_hb is None:
        true_n_hb = obs_true["n_hb"]
    if true_f_1don is None:
        true_f_1don = obs_true["f_1don"]
    if true_cov_d1d2 is None:
        true_cov_d1d2 = obs_true["cov_d1_d2"]
    if true_free_oh is None:
        true_free_oh = obs_true["f_free"]

    def _eval_scalar(samp_2d, y_1d):
        lo = np.percentile(samp_2d, 5.0, axis=1)
        hi = np.percentile(samp_2d, 95.0, axis=1)
        cov90 = float(np.mean((y_1d >= lo) & (y_1d <= hi)))
        width90 = float(np.mean(hi - lo))
        width90_med = float(np.median(hi - lo))
        rmse_mean = float(np.sqrt(np.mean((samp_2d.mean(axis=1) - y_1d) ** 2)))
        crps_vec = crps_empirical_per_case(samp_2d, y_1d)
        ranks = np.mean(samp_2d < y_1d[:, None], axis=1)
        hist, _ = np.histogram(ranks, bins=n_sbc_bins, range=(0.0, 1.0))
        return {
            "cov90": cov90,
            "width90": width90,
            "width90_median": width90_med,
            "posterior_mean_rmse": rmse_mean,
            "crps": float(np.mean(crps_vec)),
            "crps_per_case": crps_vec,
            "sbc_hist": hist.tolist(),
            "ranks": ranks,
        }

    pi_covs, pi_widths, pi_crps_list, pi_ranks_all = [], [], [], []
    pi_crps_per_case_sum = np.zeros(N, dtype=np.float64)
    for k in range(K):
        r = _eval_scalar(samples[:, :, k], pi_true[:, k])
        pi_covs.append(r["cov90"])
        pi_widths.append(r["width90"])
        pi_crps_list.append(r["crps"])
        pi_crps_per_case_sum += r["crps_per_case"] / K
        pi_ranks_all.append(r["ranks"])

    res_f1 = _eval_scalar(obs_samp["f_1don"], true_f_1don)
    res_cov = _eval_scalar(obs_samp["cov_d1_d2"], true_cov_d1d2)
    res_nhb = _eval_scalar(obs_samp["n_hb"], true_n_hb)
    res_free = _eval_scalar(obs_samp["f_free"], true_free_oh)

    pooled_ranks = np.concatenate(pi_ranks_all)
    sbc_pooled_hist, _ = np.histogram(pooled_ranks, bins=n_sbc_bins, range=(0.0, 1.0))
    boundary_stats = compute_mode_quantiles_and_boundary_contact(samples)

    out = {
        "pi_cov90_per_class": [float(x) for x in pi_covs],
        "pi_cov90_mean": float(np.mean(pi_covs)),
        "pi_width90_mean": float(np.mean(pi_widths)),
        "pi_crps_mean": float(np.mean(pi_crps_list)),
        "pi_crps_per_case": pi_crps_per_case_sum,
        "pi_l2_rmse_mean": float(np.sqrt(np.mean(np.sum((samples.mean(axis=1) - pi_true) ** 2, axis=1)))),
        # True hidden physical observables
        "f_1don_cov90": res_f1["cov90"],
        "f_1don_width90": res_f1["width90"],
        "f_1don_width90_median": res_f1["width90_median"],
        "f_1don_rmse": res_f1["posterior_mean_rmse"],
        "f_1don_crps": res_f1["crps"],
        "f_1don_crps_per_case": res_f1["crps_per_case"],
        "cov_d1d2_cov90": res_cov["cov90"],
        "cov_d1d2_width90": res_cov["width90"],
        "cov_d1d2_width90_median": res_cov["width90_median"],
        "cov_d1d2_rmse": res_cov["posterior_mean_rmse"],
        "cov_d1d2_crps": res_cov["crps"],
        "cov_d1d2_crps_per_case": res_cov["crps_per_case"],
        # Standard observables
        "n_hb_cov90": res_nhb["cov90"],
        "n_hb_width90": res_nhb["width90"],
        "n_hb_rmse": res_nhb["posterior_mean_rmse"],
        "n_hb_crps": res_nhb["crps"],
        "n_hb_crps_per_case": res_nhb["crps_per_case"],
        "free_oh_cov90": res_free["cov90"],
        "free_oh_width90": res_free["width90"],
        "free_oh_rmse": res_free["posterior_mean_rmse"],
        "free_oh_crps": res_free["crps"],
        "pi_pooled_rank_hist": sbc_pooled_hist.tolist(),
        "boundary_and_quantiles": boundary_stats,
    }

    if prior is not None and svd_R is not None:
        p0 = prior["p0"]
        proj_W = svd_R["proj_W"]
        c_samp = np.einsum("jk,nsk->nsj", proj_W, samples - p0[None, None, :])
        c_true = np.einsum("jk,nk->nj", proj_W, pi_true - p0[None, :])
        mode_covs, mode_w90s = [], []
        for j in range(proj_W.shape[0]):
            lo = np.percentile(c_samp[:, :, j], 5.0, axis=1)
            hi = np.percentile(c_samp[:, :, j], 95.0, axis=1)
            mode_covs.append(float(np.mean((c_true[:, j] >= lo) & (c_true[:, j] <= hi))))
            mode_w90s.append(float(np.mean(hi - lo)))
        out["mode_cov90_per_mode"] = mode_covs
        out["mode_width90_per_mode"] = mode_w90s
        out["null_modes56_cov90_mean"] = float(0.5 * (mode_covs[4] + mode_covs[5]))

    return out


def compute_point_estimate_metrics(
    pi_hat: np.ndarray,
    pi_true: np.ndarray,
    mol_mean_n_hb: np.ndarray,
    true_n_hb: Optional[np.ndarray] = None,
    true_f_1don: Optional[np.ndarray] = None,
    true_cov_d1d2: Optional[np.ndarray] = None,
    true_free_oh: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Evaluate a point estimate (CRPS of a point mass = MAE)."""
    obs_true = compute_molecular_observables(pi_true, mol_mean_n_hb)
    obs_hat = compute_molecular_observables(pi_hat, mol_mean_n_hb)
    if true_n_hb is None:
        true_n_hb = obs_true["n_hb"]
    if true_f_1don is None:
        true_f_1don = obs_true["f_1don"]
    if true_cov_d1d2 is None:
        true_cov_d1d2 = obs_true["cov_d1_d2"]
    if true_free_oh is None:
        true_free_oh = obs_true["f_free"]

    return {
        "pi_cov90_mean": 0.0,
        "pi_width90_mean": 0.0,
        "pi_crps_mean": float(np.mean(np.abs(pi_hat - pi_true))),
        "pi_l2_rmse_mean": float(np.sqrt(np.mean(np.sum((pi_hat - pi_true) ** 2, axis=1)))),
        "f_1don_cov90": 0.0,
        "f_1don_width90": 0.0,
        "f_1don_rmse": float(np.sqrt(np.mean((obs_hat["f_1don"] - true_f_1don) ** 2))),
        "f_1don_crps": float(np.mean(np.abs(obs_hat["f_1don"] - true_f_1don))),
        "cov_d1d2_cov90": 0.0,
        "cov_d1d2_width90": 0.0,
        "cov_d1d2_rmse": float(np.sqrt(np.mean((obs_hat["cov_d1_d2"] - true_cov_d1d2) ** 2))),
        "cov_d1d2_crps": float(np.mean(np.abs(obs_hat["cov_d1_d2"] - true_cov_d1d2))),
        "n_hb_cov90": 0.0,
        "n_hb_width90": 0.0,
        "n_hb_rmse": float(np.sqrt(np.mean((obs_hat["n_hb"] - true_n_hb) ** 2))),
        "n_hb_crps": float(np.mean(np.abs(obs_hat["n_hb"] - true_n_hb))),
        "free_oh_cov90": 0.0,
        "free_oh_width90": 0.0,
        "free_oh_rmse": float(np.sqrt(np.mean((obs_hat["f_free"] - true_free_oh) ** 2))),
        "free_oh_crps": float(np.mean(np.abs(obs_hat["f_free"] - true_free_oh))),
        "null_modes56_cov90_mean": 0.0,
    }


def compute_sample_ilr_lps(
    samples: np.ndarray,
    pi_true: np.ndarray,
    bw_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluate held-out log-predictive score log p_hat(z_true | S) in 6D ILR coordinates
    from posterior samples using BOTH:
      1. 6D whitened Gaussian KDE (Scott's bandwidth * bw_scale)
      2. 6D Multivariate Gaussian approximation
    Returns (lps_kde, lps_gauss), each shape (N,) in nats.
    """
    N, S, K = samples.shape
    D = K - 1
    H = make_helmert(K)
    z_samp = simplex_to_ilr(samples, eps=1e-6, H=H)
    z_true = simplex_to_ilr(pi_true, eps=1e-6, H=H)

    # Scott's bandwidth in D dimensions: h = S^{-1/(D+4)}
    S_use = min(S, 1024)
    idx = np.linspace(0, S - 1, S_use, dtype=int)
    h = bw_scale * (S_use ** (-1.0 / (D + 4.0)))
    const_kde = -0.5 * D * np.log(2.0 * np.pi) - D * np.log(h) - np.log(S_use)
    const_g = -0.5 * D * np.log(2.0 * np.pi)

    lps_kde = np.zeros(N, dtype=np.float64)
    lps_gauss = np.zeros(N, dtype=np.float64)

    for i in range(N):
        Z = z_samp[i, idx]  # (S_use, D)
        mu = Z.mean(axis=0)
        cov = np.cov(Z, rowvar=False) + 1e-5 * np.eye(D)
        L = np.linalg.cholesky(0.5 * (cov + cov.T))
        _, logdet_L = np.linalg.slogdet(L)

        # Whitened coordinates
        Zt = np.linalg.solve(L, (Z - mu[None, :]).T).T        # (S_use, D)
        zt = np.linalg.solve(L, z_true[i] - mu)               # (D,)

        # 6D Gaussian log-density
        lps_gauss[i] = float(const_g - logdet_L - 0.5 * np.dot(zt, zt))
        # 6D Whitened KDE log-density
        d2 = np.sum((Zt - zt[None, :]) ** 2, axis=1)
        lps_kde[i] = float(const_kde - logdet_L + logsumexp(-0.5 * d2 / (h * h)))

    return lps_kde, lps_gauss


def summarize_paired_lps_gain(
    lps_raman: np.ndarray,
    lps_joint: np.ndarray,
    n_boot: int = 10000,
    seed: int = 4242,
) -> Dict[str, float]:
    """
    Summarize paired held-out log-predictive-score gain Delta_LPS = LPS(Joint) - LPS(Raman)
    with 95% paired bootstrap CI (new hard acceptance gate replacing trivial EIG > 0!).
    """
    diff = np.asarray(lps_joint, dtype=np.float64) - np.asarray(lps_raman, dtype=np.float64)
    N = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, N, size=(n_boot, N))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    mean_nats = float(np.mean(diff))
    med_nats = float(np.median(diff))
    ln2 = float(np.log(2.0))
    return {
        "mean_lps_raman_nats": float(np.mean(lps_raman)),
        "mean_lps_joint_nats": float(np.mean(lps_joint)),
        "delta_lps_mean_nats": mean_nats,
        "delta_lps_median_nats": med_nats,
        "delta_lps_ci95_nats": [float(ci_lo), float(ci_hi)],
        "delta_lps_mean_bits": float(mean_nats / ln2),
        "delta_lps_ci95_bits": [float(ci_lo / ln2), float(ci_hi / ln2)],
        "frac_cases_improved": float(np.mean(diff > 0.0)),
        "ci95_excludes_zero_positive": bool(ci_lo > 0.0),
    }


def compute_spectral_fit(
    samples_or_point: np.ndarray,
    S_obs: np.ndarray,
    S_clean: np.ndarray,
    B: np.ndarray,
    sigma: float,
    Sigma: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    M = B.shape[0]
    if Sigma is None:
        Sigma_inv = np.eye(M, dtype=np.float64) / (sigma * sigma)
    else:
        Sigma_inv = np.linalg.inv(0.5 * (Sigma + Sigma.T))

    if samples_or_point.ndim == 2:
        S_pred = np.einsum("nk,mk->nm", samples_or_point, B)
        rmse_obs = float(np.sqrt(np.mean((S_pred - S_obs) ** 2)))
        rmse_clean = float(np.sqrt(np.mean((S_pred - S_clean) ** 2)))
        r = S_pred - S_obs
        chi2 = float(np.mean(np.einsum("nm,ml,nl->n", r, Sigma_inv, r) / M))
        return {"rmse_vs_obs": rmse_obs, "rmse_vs_clean": rmse_clean, "reduced_chi2": chi2}
    else:
        S_pred = np.einsum("nsk,mk->nsm", samples_or_point, B)
        S_mean = S_pred.mean(axis=1)
        rmse_obs = float(np.sqrt(np.mean((S_mean - S_obs) ** 2)))
        rmse_clean = float(np.sqrt(np.mean((S_mean - S_clean) ** 2)))
        r_mean = S_mean - S_obs
        chi2_mean = float(np.mean(np.einsum("nm,ml,nl->n", r_mean, Sigma_inv, r_mean) / M))
        sub = S_pred[:, :: max(1, S_pred.shape[1] // 256), :] - S_obs[:, None, :]
        chi2_draws = np.einsum("nsm,ml,nsl->ns", sub, Sigma_inv, sub) / M
        return {
            "rmse_vs_obs": rmse_obs,
            "rmse_vs_clean": rmse_clean,
            "posterior_mean_chi2": chi2_mean,
            "posterior_predictive_chi2": float(np.mean(chi2_draws)),
        }


def compute_sliced_w2_and_mmd(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    n_proj: int = 128,
    seed: int = 77,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    N, S1, K = samples_a.shape
    S2 = samples_b.shape[1]
    S_use = min(S1, S2, 512)
    dirs = rng.normal(size=(n_proj, K))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    sw2_list, mmd_list = [], []
    bw2 = 0.04

    for i in range(N):
        idx_a = np.linspace(0, S1 - 1, S_use, dtype=int)
        idx_b = np.linspace(0, S2 - 1, S_use, dtype=int)
        A = samples_a[i, idx_a]
        B_s = samples_b[i, idx_b]
        pA = np.sort(A @ dirs.T, axis=0)
        pB = np.sort(B_s @ dirs.T, axis=0)
        sw2_list.append(float(np.sqrt(np.mean((pA - pB) ** 2))))

        m = min(200, S_use)
        Am, Bm = A[:m], B_s[:m]
        Kaa = np.exp(-np.sum((Am[:, None, :] - Am[None, :, :]) ** 2, axis=-1) / (2.0 * bw2))
        Kbb = np.exp(-np.sum((Bm[:, None, :] - Bm[None, :, :]) ** 2, axis=-1) / (2.0 * bw2))
        Kab = np.exp(-np.sum((Am[:, None, :] - Bm[None, :, :]) ** 2, axis=-1) / (2.0 * bw2))
        np.fill_diagonal(Kaa, 0.0)
        np.fill_diagonal(Kbb, 0.0)
        mmd2 = (Kaa.sum() / (m * (m - 1))) + (Kbb.sum() / (m * (m - 1))) - 2.0 * Kab.mean()
        mmd_list.append(float(np.sqrt(max(mmd2, 0.0))))

    return {
        "sliced_w2_mean": float(np.mean(sw2_list)),
        "sliced_w2_median": float(np.median(sw2_list)),
        "mmd_mean": float(np.mean(mmd_list)),
        "mmd_median": float(np.median(mmd_list)),
    }


def compute_entropy_and_eig(
    samples_raman: np.ndarray,
    samples_joint: np.ndarray,
    prior: Dict[str, np.ndarray],
) -> Dict[str, float]:
    p0 = prior["p0"]
    inv_sqrt = prior["Sigma_p_inv_sqrt"]
    D = inv_sqrt.shape[0]
    N = len(samples_raman)
    H_prior = 0.5 * D * np.log(2.0 * np.pi * np.e)

    def _stats(samples):
        H_list, tr_list = [], []
        for i in range(N):
            xi = (samples[i] - p0[None, :]) @ inv_sqrt.T
            cov = np.cov(xi, rowvar=False) + 1e-8 * np.eye(D)
            _, logdet = np.linalg.slogdet(cov)
            H_list.append(0.5 * (D * np.log(2.0 * np.pi * np.e) + logdet))
            tr_list.append(float(np.trace(cov)))
        return np.array(H_list), np.array(tr_list)

    H_r, tr_r = _stats(samples_raman)
    H_j, tr_j = _stats(samples_joint)
    eig_ir_nats = H_r - H_j
    eig_ir_bits = eig_ir_nats / np.log(2.0)

    return {
        "H_prior_whitened_nats": float(H_prior),
        "H_raman_mean_nats": float(np.mean(H_r)),
        "H_joint_mean_nats": float(np.mean(H_j)),
        "eig_raman_over_prior_nats": float(np.mean(H_prior - H_r)),
        "eig_ir_over_raman_nats": float(np.mean(eig_ir_nats)),
        "eig_ir_over_raman_bits": float(np.mean(eig_ir_bits)),
        "eig_ir_over_raman_median_bits": float(np.median(eig_ir_bits)),
        "trace_var_raman_mean": float(np.mean(tr_r)),
        "trace_var_joint_mean": float(np.mean(tr_j)),
        "trace_var_reduction_pct": float(100.0 * (1.0 - np.mean(tr_j) / np.mean(tr_r))),
        "per_case_eig_bits": eig_ir_bits,
    }
