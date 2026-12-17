"""
b0_core.forward_operator:
Exact published SPC/E HOD-in-D2O vibrational spectroscopic map:
- Auer, Kumar, Schmidt & Skinner, PNAS 104, 14215-14220 (2007), Table 1:
    omega_10(E)    = 3761.6 - 5060.4 * E - 86225.0 * E^2   [cm^-1]
    mu'(E)/mu'_g   = 0.71116 + 75.591 * E                  [non-Condon IR]
    alpha'(E)/a'_g = 1.2142 + 3.6206 * E                   [near-Condon isotropic Raman]
- Auer & Skinner, J. Chem. Phys. 128, 224511 (2008), Table I:
    x_10(omega_10) = 0.19285 - 1.7261e-5 * omega_10        [a.u. / Bohr]
- Spectral intensity weights per OH oscillator:
    I_Raman(E) = |alpha'(E) * x_10(omega_10(E))|^2
    I_IR(E)    = |mu'(E)    * x_10(omega_10(E))|^2

Also includes a mismatched Mikenda geometric map omega(R_O...H) for optional B0c checks.
"""

from typing import Dict, Tuple
import numpy as np
from .descriptors import K_MOTIFS

# Verified published SPC/E map constants (Auer et al. PNAS 2007; Auer & Skinner JCP 2008)
SKINNER_SPCE_PARAMS = {
    "citation_freq_dipole": "Auer, Kumar, Schmidt & Skinner, PNAS 104, 14215 (2007), Table 1",
    "citation_x10": "Auer & Skinner, J. Chem. Phys. 128, 224511 (2008), Table I",
    "citation_spce": "Berendsen, Grigera & Straatsma, J. Phys. Chem. 91, 6269 (1987)",
    "r_cut_ang": 7.831,
    "omega_c0": 3761.6,
    "omega_c1": -5060.4,
    "omega_c2": -86225.0,
    "x10_c0": 0.19285,
    "x10_c1": -1.7261e-5,
    "mu_prime_c0": 0.71116,
    "mu_prime_c1": 75.591,
    "alpha_prime_c0": 1.2142,
    "alpha_prime_c1": 3.6206,
}

# Spectral grid: 2950 - 3800 cm^-1, 10 cm^-1 step (M = 86 channels)
GRID_MIN_CM1 = 2950.0
GRID_MAX_CM1 = 3800.0
GRID_N_POINTS = 86
GAUSSIAN_SIGMA_CM1 = 25.0  # FWHM = 58.87 cm^-1


def evaluate_skinner_spce(E_au: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate exact SPC/E Skinner local-mode frequency and Raman/IR oscillator weights.
    Clips extreme rare out-of-range fields strictly to physical bounds so mu', alpha', x10 > 0.
    """
    p = SKINNER_SPCE_PARAMS
    E = np.asarray(E_au, dtype=np.float64)
    # Prevent unphysical negative frequencies/dipoles for rare extreme fields
    E_safe = np.clip(E, -0.015, 0.10)
    omega = p["omega_c0"] + p["omega_c1"] * E_safe + p["omega_c2"] * (E_safe ** 2)
    x10 = np.maximum(p["x10_c0"] + p["x10_c1"] * omega, 0.05)
    alpha_p = np.maximum(p["alpha_prime_c0"] + p["alpha_prime_c1"] * E_safe, 0.5)
    mu_p = np.maximum(p["mu_prime_c0"] + p["mu_prime_c1"] * E_safe, 0.25)

    I_raman = (alpha_p * x10) ** 2
    I_ir = (mu_p * x10) ** 2
    return omega, I_raman, I_ir


def evaluate_mikenda_mismatch(R_OH_acc: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Mismatched empirical distance-only map (Mikenda 1986 style) used strictly
    as an out-of-model stress operator (NOT the primary forward operator).
    """
    R = np.clip(np.asarray(R_OH_acc, dtype=np.float64), 1.35, 4.0)
    omega = 3707.0 - 4.1e4 * np.exp(-2.60 * R)
    x10 = np.maximum(0.19285 - 1.7261e-5 * omega, 0.05)
    # Approximate non-Condon IR weighting from frequency redshift alone
    d_omega = np.maximum(3707.0 - omega, 0.0)
    mu_p = 0.71116 + 0.0115 * d_omega
    I_raman = (1.25 * x10) ** 2
    I_ir = (mu_p * x10) ** 2
    return omega, I_raman, I_ir


def make_spectral_grid(
    w_min: float = GRID_MIN_CM1,
    w_max: float = GRID_MAX_CM1,
    n_pts: int = GRID_N_POINTS,
    sigma_g: float = GAUSSIAN_SIGMA_CM1,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Build wavenumber grid and normalized Gaussian convolution kernel (no subnormals)."""
    grid = np.linspace(w_min, w_max, n_pts, dtype=np.float64)
    dw = float(grid[1] - grid[0])
    diff = grid[:, None] - grid[None, :]
    z2 = 0.5 * (diff / sigma_g) ** 2
    G = np.zeros_like(z2)
    mask = z2 < 30.0
    G[mask] = np.exp(-z2[mask]) / (np.sqrt(2.0 * np.pi) * sigma_g)
    return grid, G, dw


def broaden_oscillators(
    omega: np.ndarray,
    weights: np.ndarray,
    grid: np.ndarray,
    G: np.ndarray,
    dw: float,
) -> np.ndarray:
    """Histogram + Gaussian-broaden an ensemble of OH oscillators to a mean per-OH spectrum."""
    if len(omega) == 0:
        return np.zeros(len(grid), dtype=np.float64)
    hist, _ = np.histogram(
        omega,
        bins=len(grid),
        range=(grid[0] - 0.5 * dw, grid[-1] + 0.5 * dw),
        weights=weights,
    )
    return np.sum(G * (hist / len(omega))[None, :], axis=1) * dw


def build_basis_matrices(
    table: Dict[str, np.ndarray],
    mask: np.ndarray,
    sigma_g: float = GAUSSIAN_SIGMA_CM1,
    scale_R: float = None,
    scale_I: float = None,
    ref_weights: np.ndarray = None,
) -> Dict[str, np.ndarray]:
    """
    Build K=7 motif basis matrices B_Raman, B_IR (M x K) from real OH bonds
    selected by `mask`. If `scale_R`/`scale_I` are None, normalize each modality
    by a single global scalar so the reference mixture peak equals 1.0
    (preserving relative per-OH oscillator strength across motifs!).
    """
    grid, G, dw = make_spectral_grid(sigma_g=sigma_g)
    E_sub = table["E_au"][mask]
    m_sub = table["motif_id"][mask]
    n_hb_sub = table["n_hb"][mask].astype(np.float64)
    this_don_sub = table["this_don"][mask].astype(np.float64)

    omega, I_r, I_i = evaluate_skinner_spce(E_sub)

    B_R_raw = np.zeros((len(grid), K_MOTIFS), dtype=np.float64)
    B_I_raw = np.zeros((len(grid), K_MOTIFS), dtype=np.float64)
    motif_counts = np.zeros(K_MOTIFS, dtype=np.int64)
    motif_mean_n_hb = np.zeros(K_MOTIFS, dtype=np.float64)
    motif_free_frac = np.zeros(K_MOTIFS, dtype=np.float64)
    motif_mean_omega = np.zeros(K_MOTIFS, dtype=np.float64)
    motif_mean_E = np.zeros(K_MOTIFS, dtype=np.float64)
    motif_mean_I_r = np.zeros(K_MOTIFS, dtype=np.float64)
    motif_mean_I_i = np.zeros(K_MOTIFS, dtype=np.float64)

    for k in range(K_MOTIFS):
        idx = m_sub == k
        cnt = int(idx.sum())
        if cnt == 0:
            raise ValueError(f"Motif {k} has 0 samples in the selected subset!")
        motif_counts[k] = cnt
        B_R_raw[:, k] = broaden_oscillators(omega[idx], I_r[idx], grid, G, dw)
        B_I_raw[:, k] = broaden_oscillators(omega[idx], I_i[idx], grid, G, dw)
        motif_mean_n_hb[k] = float(n_hb_sub[idx].mean())
        motif_free_frac[k] = float(np.mean(this_don_sub[idx] == 0.0))
        motif_mean_omega[k] = float(omega[idx].mean())
        motif_mean_E[k] = float(E_sub[idx].mean())
        motif_mean_I_r[k] = float(I_r[idx].mean())
        motif_mean_I_i[k] = float(I_i[idx].mean())

    if ref_weights is None:
        w_ref = motif_counts / motif_counts.sum()
    else:
        w_ref = np.asarray(ref_weights, dtype=np.float64)

    if scale_R is None:
        scale_R = float(np.max(B_R_raw @ w_ref))
    if scale_I is None:
        scale_I = float(np.max(B_I_raw @ w_ref))

    return {
        "grid": grid,
        "B_Raman": B_R_raw / scale_R,
        "B_IR": B_I_raw / scale_I,
        "B_Raman_raw": B_R_raw,
        "B_IR_raw": B_I_raw,
        "scale_R": float(scale_R),
        "scale_I": float(scale_I),
        "motif_counts": motif_counts,
        "motif_mean_n_hb": motif_mean_n_hb,
        "motif_free_frac": motif_free_frac,
        "motif_mean_omega": motif_mean_omega,
        "motif_mean_E": motif_mean_E,
        "motif_mean_I_r": motif_mean_I_r,
        "motif_mean_I_i": motif_mean_I_i,
    }


def synthesize_disjoint_test_spectra(
    table: Dict[str, np.ndarray],
    test_mask: np.ndarray,
    w_targets: np.ndarray,
    scale_R: float,
    scale_I: float,
    sigma_noise: float,
    n_oh_per_ensemble: int = 2000,
    sigma_g: float = GAUSSIAN_SIGMA_CM1,
    rng: np.random.Generator = None,
) -> Dict[str, np.ndarray]:
    """
    B0b Disjoint Real-OH Test Spectrum Synthesis (zero inverse crime!):
    For each target composition w* in `w_targets`, sample `n_oh_per_ensemble`
    actual OH oscillators from the DISJOINT test-block frames according to
    multinomial(n_oh_per_ensemble, w*), compute their actual empirical composition
    w_emp, actual mean <n_HB>, actual free-OH fraction, and exact broadened
    Skinner SPC/E Raman & IR spectra + experimental Gaussian noise.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    grid, G, dw = make_spectral_grid(sigma_g=sigma_g)
    E_te = table["E_au"][test_mask]
    m_te = table["motif_id"][test_mask]
    n_hb_te = table["n_hb"][test_mask].astype(np.float64)
    don_te = table["this_don"][test_mask].astype(np.float64)
    omega_te, Ir_te, Ii_te = evaluate_skinner_spce(E_te)

    # Pre-index disjoint test OH oscillators by motif
    pool_idx = [np.flatnonzero(m_te == k) for k in range(K_MOTIFS)]

    n_cases = len(w_targets)
    S_R_clean = np.zeros((n_cases, len(grid)), dtype=np.float64)
    S_I_clean = np.zeros((n_cases, len(grid)), dtype=np.float64)
    w_empirical = np.zeros((n_cases, K_MOTIFS), dtype=np.float64)
    true_n_hb = np.zeros(n_cases, dtype=np.float64)
    true_free_oh = np.zeros(n_cases, dtype=np.float64)

    for i in range(n_cases):
        counts = rng.multinomial(n_oh_per_ensemble, w_targets[i])
        chosen_list = []
        for k in range(K_MOTIFS):
            if counts[k] > 0:
                chosen_list.append(rng.choice(pool_idx[k], size=counts[k], replace=True))
        chosen = np.concatenate(chosen_list)
        w_empirical[i] = counts / float(n_oh_per_ensemble)
        true_n_hb[i] = float(n_hb_te[chosen].mean())
        true_free_oh[i] = float(np.mean(don_te[chosen] == 0.0))

        sr = broaden_oscillators(omega_te[chosen], Ir_te[chosen], grid, G, dw) / scale_R
        si = broaden_oscillators(omega_te[chosen], Ii_te[chosen], grid, G, dw) / scale_I
        S_R_clean[i] = sr
        S_I_clean[i] = si

    S_R_obs = S_R_clean + rng.normal(0.0, sigma_noise, size=S_R_clean.shape)
    S_I_obs = S_I_clean + rng.normal(0.0, sigma_noise, size=S_I_clean.shape)

    return {
        "S_Raman_clean": S_R_clean,
        "S_IR_clean": S_I_clean,
        "S_Raman_obs": S_R_obs,
        "S_IR_obs": S_I_obs,
        "w_target": w_targets.copy(),
        "w_empirical": w_empirical,
        "true_n_hb": true_n_hb,
        "true_free_oh": true_free_oh,
    }
