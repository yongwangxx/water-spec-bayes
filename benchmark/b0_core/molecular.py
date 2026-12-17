"""
b0_core.molecular:
Whole-molecule 7-topology reparameterization (pi in Delta^6, exact intramolecular pairing w_OH = M @ pi),
exact donor-acceptor conservation audit, prior-whitened SVD with fixed & free experimental scales (a_R, a_IR)
and bulk conservation constraints, unwhitened disproportionation sensitivity (Modes A & B),
bulk vs. under-coordinated feasible simplex range analysis, and whole-molecule disjoint test synthesis.
"""

from typing import Dict, Optional, Tuple
import numpy as np

from .descriptors import K_MOTIFS
from .forward_operator import (
    GAUSSIAN_SIGMA_CM1,
    broaden_oscillators,
    build_basis_matrices,
    evaluate_skinner_spce,
    make_spectral_grid,
)

K_MOL = 7

MOL_NAMES = [
    "M0: DDAA (2d, 2a)",
    "M1: DDAAA (2d, 3+a)",
    "M2: DDA (2d, 0-1a)",
    "M3: DAA (1d, 2+a)",
    "M4: DA (1d, 0-1a)",
    "M5: AA (0d, 2+a)",
    "M6: Free (0d, 0-1a)",
]

MOL_SHORT = ["DDAA", "DDAAA", "DDA", "DAA", "DA", "AA", "Free"]

# Exact linear map w_OH = M_OH_FROM_MOL @ pi (det = 1/4).
# Guarantees intramolecular pairing (w_4 <= w_6, w_5 <= w_7) identically for all pi in Delta^6!
M_OH_FROM_MOL = np.array(
    [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # DDAA  (2d, 2a)  -> 2x M1
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # DDAAA (2d, 3+a) -> 2x M2
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # DDA   (2d, 0-1a)-> 2x M3
        [0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0],  # DAA   (1d, 2+a) -> 1x M4 + 1x M6
        [0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0],  # DA    (1d, 0-1a)-> 1x M5 + 1x M7
        [0.0, 0.0, 0.0, 0.5, 0.0, 1.0, 0.0],  # AA    (0d, 2+a) -> 2x M6
        [0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 1.0],  # Free  (0d, 0-1a)-> 2x M7
    ],
    dtype=np.float64,
)

# Physical molecular disproportionation near-null modes:
# Mode A: 2 DA  <-> DDA  + Free  (partner-arm donation correlation at 0-1 acceptors)
# Mode B: 2 DAA <-> DDAA + AA    (partner-arm donation correlation at 2+ acceptors)
V_MODE_A = np.array([0.0, 0.0, 1.0, 0.0, -2.0, 0.0, 1.0], dtype=np.float64)
V_MODE_B = np.array([1.0, 0.0, 0.0, -2.0, 0.0, 1.0, 0.0], dtype=np.float64)


def make_helmert(K: int = K_MOL) -> np.ndarray:
    """Orthonormal Helmert basis H (K x (K-1)) with H^T H = I and H^T 1 = 0."""
    H = np.zeros((K, K - 1), dtype=np.float64)
    for j in range(K - 1):
        H[: j + 1, j] = 1.0 / np.sqrt((j + 1) * (j + 2))
        H[j + 1, j] = -(j + 1) / np.sqrt((j + 1) * (j + 2))
    return H


def assign_molecular_topology(table: Dict[str, np.ndarray], frame_ids: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Assign each OH bond in `oh_table.npz` to its parent whole-molecule H-bond class (0..6),
    pair every molecule's exact 2 OH indices, build frame-level molecular fractions `pi_frames`,
    and assert machine-precision exactness max|M @ pi - w_oh| == 0.
    """
    fids = table["frame_id"]
    cond = table["cond_tag"]
    split = table["split_tag"]
    td = table["this_don"].astype(np.int32)
    od = table["other_don"].astype(np.int32)
    na = table["n_acc"].astype(np.int32)
    nhb = table["n_hb"].astype(np.int32)
    z = table["z"]
    mid = table["motif_id"].astype(np.int32)

    n_don_mol = td + od
    mol_id_oh = np.full(len(td), -1, dtype=np.int32)
    mol_id_oh[(n_don_mol == 2) & (na == 2)] = 0
    mol_id_oh[(n_don_mol == 2) & (na >= 3)] = 1
    mol_id_oh[(n_don_mol == 2) & (na <= 1)] = 2
    mol_id_oh[(n_don_mol == 1) & (na >= 2)] = 3
    mol_id_oh[(n_don_mol == 1) & (na <= 1)] = 4
    mol_id_oh[(n_don_mol == 0) & (na >= 2)] = 5
    mol_id_oh[(n_don_mol == 0) & (na <= 1)] = 6
    assert np.all(mol_id_oh >= 0), "Unassigned molecular topology!"

    # Exact 2-OH pairing across all molecules via (frame_id, z, n_acc, n_don_mol, this_don)
    order = np.lexsort((td, n_don_mol, na, z, fids))
    oh_pairs = order.reshape(-1, 2)
    assert np.all(fids[oh_pairs[:, 0]] == fids[oh_pairs[:, 1]])
    assert np.all(z[oh_pairs[:, 0]] == z[oh_pairs[:, 1]])
    assert np.all(na[oh_pairs[:, 0]] == na[oh_pairs[:, 1]])
    assert np.all(n_don_mol[oh_pairs[:, 0]] == n_don_mol[oh_pairs[:, 1]])
    assert np.all((td[oh_pairs[:, 0]] + td[oh_pairs[:, 1]]) == n_don_mol[oh_pairs[:, 0]])

    mol_class = mol_id_oh[oh_pairs[:, 0]]
    mol_frame_id = fids[oh_pairs[:, 0]]
    mol_cond = cond[oh_pairs[:, 0]]
    mol_split = split[oh_pairs[:, 0]]
    mol_n_don = n_don_mol[oh_pairs[:, 0]]
    mol_n_acc = na[oh_pairs[:, 0]]
    mol_n_hb = nhb[oh_pairs[:, 0]]
    mol_z = z[oh_pairs[:, 0]]

    # Frame-level molecular fractions and exact linear map verification
    n_frames = len(frame_ids)
    pi_frames = np.zeros((n_frames, K_MOL), dtype=np.float64)
    n_mol_per_frame = np.zeros(n_frames, dtype=np.int32)
    max_map_err = 0.0

    # Fast grouped counting via bincount on frame_id * K + class
    counts_mol = np.bincount(mol_frame_id * K_MOL + mol_class, minlength=n_frames * K_MOL).reshape(n_frames, K_MOL)
    n_mol_per_frame = counts_mol.sum(axis=1)
    pi_frames = counts_mol / n_mol_per_frame[:, None]

    counts_oh = np.bincount(fids * K_MOTIFS + mid, minlength=n_frames * K_MOTIFS).reshape(n_frames, K_MOTIFS)
    w_oh_frames = counts_oh / counts_oh.sum(axis=1, keepdims=True)
    max_map_err = float(np.max(np.abs((pi_frames @ M_OH_FROM_MOL.T) - w_oh_frames)))
    assert max_map_err < 1e-14, f"Exact molecular mapping failed: max_err={max_map_err}"

    return {
        "mol_id_oh": mol_id_oh,
        "oh_pairs": oh_pairs,
        "mol_class": mol_class,
        "mol_frame_id": mol_frame_id,
        "mol_cond": mol_cond,
        "mol_split": mol_split,
        "mol_n_don": mol_n_don,
        "mol_n_acc": mol_n_acc,
        "mol_n_hb": mol_n_hb,
        "mol_z": mol_z,
        "pi_frames": pi_frames,
        "n_mol_per_frame": n_mol_per_frame,
        "max_map_err": max_map_err,
    }


def audit_exact_conservation(
    mol_data: Dict[str, np.ndarray], frame_conds: np.ndarray
) -> Dict:
    """
    Bug Check #4: Exact per-frame donor-acceptor conservation audit on periodic bulk frames
    and under-coordinated frames, separating:
      (1) Exact raw bipartite directed H-bond handshaking (identically 0.0 per frame),
      (2) Clipped binary-donor vs unclipped-acceptor offset in oh_table.npz
          (this_don = (is_hb.sum(axis=1) > 0) clips rare bifurcated donors to 1 while
           n_acc = is_hb.sum(axis=0) counts all directed H-bonds -> always <= 0, mean -0.00761),
      (3) Coarse 7-class bin-lumping bias (treating 0-1a as 1a, 2+a as 2a, 3+a as 3a -> -0.0312).
    """
    mfid = mol_data["mol_frame_id"]
    m_diff = (mol_data["mol_n_don"] - mol_data["mol_n_acc"]).astype(np.float64)
    n_frames = len(frame_conds)
    frame_sum_diff = np.bincount(mfid, weights=m_diff, minlength=n_frames)
    frame_mean_diff = frame_sum_diff / mol_data["n_mol_per_frame"]

    bulk_m = frame_conds == 0
    under_m = frame_conds == 1
    pi_bulk = mol_data["pi_frames"][bulk_m]

    # Nominal integer class (d - a): [DDAA: 2-2=0, DDAAA: 2-3=-1, DDA: 2-1=+1, DAA: 1-2=-1, DA: 1-1=0, AA: 0-2=-2, Free: 0-1=-1]
    c_nom_1a = np.array([0.0, -1.0, 1.0, -1.0, 0.0, -2.0, -1.0])
    c_nom_free0a = np.array([0.0, -1.0, 1.0, -1.0, 0.0, -2.0, 0.0])

    # Empirical bulk class-mean (d - a)
    m_bulk_mask = mol_data["mol_cond"] == 0
    c_emp_bulk = np.array(
        [
            float(np.mean(mol_data["mol_n_don"][m_bulk_mask & (mol_data["mol_class"] == j)]
                          - mol_data["mol_n_acc"][m_bulk_mask & (mol_data["mol_class"] == j)]))
            for j in range(K_MOL)
        ],
        dtype=np.float64,
    )

    nom_1a_vals = pi_bulk @ c_nom_1a
    nom_free0_vals = pi_bulk @ c_nom_free0a
    emp_class_vals = pi_bulk @ c_emp_bulk

    return {
        "n_bulk_frames": int(bulk_m.sum()),
        "n_undercoord_frames": int(under_m.sum()),
        "bulk_raw_sum_d_minus_a_per_mol": {
            "mean": float(np.mean(frame_mean_diff[bulk_m])),
            "std": float(np.std(frame_mean_diff[bulk_m], ddof=1)),
            "min": float(np.min(frame_mean_diff[bulk_m])),
            "max": float(np.max(frame_mean_diff[bulk_m])),
            "frac_exactly_zero": float(np.mean(frame_mean_diff[bulk_m] == 0.0)),
            "all_non_positive": bool(np.all(frame_mean_diff[bulk_m] <= 1e-12)),
        },
        "undercoord_raw_sum_d_minus_a_per_mol": {
            "mean": float(np.mean(frame_mean_diff[under_m])),
            "std": float(np.std(frame_mean_diff[under_m], ddof=1)),
            "min": float(np.min(frame_mean_diff[under_m])),
            "max": float(np.max(frame_mean_diff[under_m])),
            "frac_exactly_zero": float(np.mean(frame_mean_diff[under_m] == 0.0)),
            "all_non_positive": bool(np.all(frame_mean_diff[under_m] <= 1e-12)),
        },
        "bulk_class_binned_approx": {
            "c_nominal_1a": c_nom_1a.tolist(),
            "mean_nominal_1a": float(np.mean(nom_1a_vals)),
            "std_nominal_1a": float(np.std(nom_1a_vals, ddof=1)),
            "c_nominal_free0a": c_nom_free0a.tolist(),
            "mean_nominal_free0a": float(np.mean(nom_free0_vals)),
            "c_empirical_bulk": c_emp_bulk.tolist(),
            "mean_empirical_bulk": float(np.mean(emp_class_vals)),
            "std_empirical_bulk": float(np.std(emp_class_vals, ddof=1)),
        },
        "explanation": (
            "In periodic bulk water, raw directed Luzar-Chandler H-bond counts satisfy sum(d_raw) = sum(a_raw) "
            "identically by graph handshaking. In the locked oh_table.npz cache, this_don = (is_hb.sum(axis=1) > 0) "
            "clips rare bifurcated OH donors (1 H donating simultaneously to 2 O acceptors) to 1, whereas "
            "n_acc = is_hb.sum(axis=0) counts all directed H-bonds without clipping. Consequently, raw "
            "(sum d - sum a)/N_mol is strictly <= 0 in 100% of frames, equals 0.0000 in 64.6% of bulk frames, "
            "and has mean -0.00761 H-bonds/mol (precisely minus the 0.76% per-molecule bifurcated-donor rate). "
            "Assigning nominal integer acceptor counts to the coarse 0-1a / 2+a / 3+a topology bins adds a "
            "further bin-lumping bias (-0.0312/mol with Free=1a, or -0.0060/mol with Free=0a)."
        ),
    }


def compute_molecular_observables(
    pi: np.ndarray, mol_mean_n_hb: np.ndarray
) -> Dict[str, np.ndarray]:
    """
    Compute exact physical observables from molecular topology fractions pi (..., 7):
      - f_2don    = pi_DDAA + pi_DDAAA + pi_DDA
      - f_1don    = pi_DAA + pi_DA                     (TRUE hidden observable #1)
      - f_0don    = pi_AA + pi_Free
      - p_d       = f_2don + 0.5 * f_1don              (single-OH donation probability)
      - f_free    = 1 - p_d                            (free-OH fraction, directly visible)
      - cov_d1_d2 = f_2don - p_d^2                     (TRUE hidden observable #2: two-arm covariance)
      - n_hb      = pi @ mol_mean_n_hb                 (mean H-bonds per molecule)
    """
    f_2don = pi[..., 0] + pi[..., 1] + pi[..., 2]
    f_1don = pi[..., 3] + pi[..., 4]
    f_0don = pi[..., 5] + pi[..., 6]
    p_d = f_2don + 0.5 * f_1don
    f_free = 1.0 - p_d
    cov_d1_d2 = f_2don - p_d * p_d
    n_hb = np.einsum("...k,k->...", pi, mol_mean_n_hb)
    return {
        "f_2don": f_2don,
        "f_1don": f_1don,
        "f_0don": f_0don,
        "p_d": p_d,
        "f_free": f_free,
        "cov_d1_d2": cov_d1_d2,
        "n_hb": n_hb,
    }


def build_molecular_basis(
    table: Dict[str, np.ndarray],
    mol_data: Dict[str, np.ndarray],
    oh_mask: np.ndarray,
    sigma_g: float = GAUSSIAN_SIGMA_CM1,
    scale_R: Optional[float] = None,
    scale_I: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """
    Build whole-molecule spectral basis matrices B_mol = B_OH @ M (retaining exact
    per-OH absolute cross-sections with a single global scalar normalization per modality;
    NO column normalization!).
    """
    oh_basis = build_basis_matrices(
        table, oh_mask, sigma_g=sigma_g, scale_R=scale_R, scale_I=scale_I
    )
    B_R_mol = oh_basis["B_Raman"] @ M_OH_FROM_MOL
    B_I_mol = oh_basis["B_IR"] @ M_OH_FROM_MOL

    # Per-molecule class statistics strictly on oh_mask
    mol_id_sub = mol_data["mol_id_oh"][oh_mask]
    nhb_sub = table["n_hb"][oh_mask].astype(np.float64)
    E_sub = table["E_au"][oh_mask].astype(np.float64)
    omega_sub, Ir_sub, Ii_sub = evaluate_skinner_spce(E_sub)

    mol_counts = np.zeros(K_MOL, dtype=np.int64)
    mol_mean_n_hb = np.zeros(K_MOL, dtype=np.float64)
    mol_mean_E = np.zeros(K_MOL, dtype=np.float64)
    mol_mean_omega = np.zeros(K_MOL, dtype=np.float64)
    mol_mean_I_r = np.zeros(K_MOL, dtype=np.float64)
    mol_mean_I_i = np.zeros(K_MOL, dtype=np.float64)
    mol_n_don_class = np.array([2.0, 2.0, 2.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    mol_free_frac = 1.0 - 0.5 * mol_n_don_class  # exact free-OH fraction per molecular class

    for j in range(K_MOL):
        idx = mol_id_sub == j
        cnt_oh = int(idx.sum())
        assert cnt_oh > 0 and cnt_oh % 2 == 0, f"Class {j} has invalid OH count {cnt_oh}"
        mol_counts[j] = cnt_oh // 2
        mol_mean_n_hb[j] = float(nhb_sub[idx].mean())
        mol_mean_E[j] = float(E_sub[idx].mean())
        mol_mean_omega[j] = float(omega_sub[idx].mean())
        mol_mean_I_r[j] = float(Ir_sub[idx].mean())
        mol_mean_I_i[j] = float(Ii_sub[idx].mean())

    return {
        "grid": oh_basis["grid"],
        "B_Raman": B_R_mol,
        "B_IR": B_I_mol,
        "B_Raman_OH": oh_basis["B_Raman"],
        "B_IR_OH": oh_basis["B_IR"],
        "scale_R": oh_basis["scale_R"],
        "scale_I": oh_basis["scale_I"],
        "mol_counts": mol_counts,
        "mol_mean_n_hb": mol_mean_n_hb,
        "mol_free_frac": mol_free_frac,
        "mol_n_don_class": mol_n_don_class,
        "mol_mean_E": mol_mean_E,
        "mol_mean_omega": mol_mean_omega,
        "mol_mean_I_r": mol_mean_I_r,
        "mol_mean_I_i": mol_mean_I_i,
    }


def synthesize_disjoint_molecular_spectra(
    table: Dict[str, np.ndarray],
    mol_data: Dict[str, np.ndarray],
    mol_pool_mask: np.ndarray,
    pi_targets: np.ndarray,
    scale_R: float,
    scale_I: float,
    sigma_noise: float,
    n_mol_per_ensemble: int = 12500,
    sigma_g: float = GAUSSIAN_SIGMA_CM1,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, np.ndarray]:
    """
    Whole-molecule disjoint test spectrum synthesis (100% intramolecular pairing preserved!).
    For each target pi* in `pi_targets`, samples `n_mol_per_ensemble` intact water molecules
    (= 2 * n_mol_per_ensemble OH oscillators) from `mol_pool_mask`, pulling BOTH OH arms of
    every sampled molecule together, and computes exact Skinner SPC/E Raman & IR spectra.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    grid, G, dw = make_spectral_grid(sigma_g=sigma_g)
    omega_all, Ir_all, Ii_all = evaluate_skinner_spce(table["E_au"])

    oh_pairs = mol_data["oh_pairs"][mol_pool_mask]      # (N_pool, 2)
    m_class = mol_data["mol_class"][mol_pool_mask]      # (N_pool,)
    m_nhb = mol_data["mol_n_hb"][mol_pool_mask].astype(np.float64)

    pool_by_class = [np.flatnonzero(m_class == j) for j in range(K_MOL)]
    for j in range(K_MOL):
        if len(pool_by_class[j]) == 0:
            raise ValueError(f"Molecular class {j} ({MOL_SHORT[j]}) empty in pool!")

    n_cases = len(pi_targets)
    S_R_clean = np.zeros((n_cases, len(grid)), dtype=np.float64)
    S_I_clean = np.zeros((n_cases, len(grid)), dtype=np.float64)
    pi_emp = np.zeros((n_cases, K_MOL), dtype=np.float64)
    true_n_hb = np.zeros(n_cases, dtype=np.float64)
    true_f_1don = np.zeros(n_cases, dtype=np.float64)
    true_cov_d1d2 = np.zeros(n_cases, dtype=np.float64)
    true_free_oh = np.zeros(n_cases, dtype=np.float64)

    for i in range(n_cases):
        counts = rng.multinomial(n_mol_per_ensemble, pi_targets[i])
        chosen_mols = []
        for j in range(K_MOL):
            if counts[j] > 0:
                chosen_mols.append(rng.choice(pool_by_class[j], size=counts[j], replace=True))
        cm = np.concatenate(chosen_mols)
        oh_idx = oh_pairs[cm].ravel()

        pi_i = counts / float(n_mol_per_ensemble)
        pi_emp[i] = pi_i
        true_n_hb[i] = float(m_nhb[cm].mean())
        f2 = pi_i[0] + pi_i[1] + pi_i[2]
        f1 = pi_i[3] + pi_i[4]
        pd = f2 + 0.5 * f1
        true_f_1don[i] = float(f1)
        true_cov_d1d2[i] = float(f2 - pd * pd)
        true_free_oh[i] = float(1.0 - pd)

        S_R_clean[i] = broaden_oscillators(omega_all[oh_idx], Ir_all[oh_idx], grid, G, dw) / scale_R
        S_I_clean[i] = broaden_oscillators(omega_all[oh_idx], Ii_all[oh_idx], grid, G, dw) / scale_I

    S_R_obs = S_R_clean + rng.normal(0.0, sigma_noise, size=S_R_clean.shape)
    S_I_obs = S_I_clean + rng.normal(0.0, sigma_noise, size=S_I_clean.shape)

    return {
        "S_Raman_clean": S_R_clean,
        "S_IR_clean": S_I_clean,
        "S_Raman_obs": S_R_obs,
        "S_IR_obs": S_I_obs,
        "pi_target": pi_targets.copy(),
        "pi_empirical": pi_emp,
        "true_n_hb": true_n_hb,
        "true_f_1don": true_f_1don,
        "true_cov_d1d2": true_cov_d1d2,
        "true_free_oh": true_free_oh,
    }


def _svd_from_cov(
    B_R: np.ndarray,
    B_I: np.ndarray,
    Sigma_p: np.ndarray,
    p0: np.ndarray,
    sigma: float,
    free_scale: bool = False,
    joint: bool = False,
    constraint_c: Optional[np.ndarray] = None,
    Sigma_obs: Optional[np.ndarray] = None,
) -> Dict:
    """
    Prior-whitened SVD in the tangent/ILR subspace of Sigma_p, with optional:
      - Exact Schur-complement marginalization of free experimental scale(s) a_R (, a_IR),
      - Exact linear conservation constraint c^T (pi - p0) = 0 (reducing rank 6 -> 5),
      - General noise+discrepancy covariance Sigma_obs.
    """
    Sp = 0.5 * (Sigma_p + Sigma_p.T)
    if constraint_c is not None:
        denom = float(constraint_c @ Sp @ constraint_c)
        Sp = Sp - np.outer(Sp @ constraint_c, Sp @ constraint_c) / denom
        Sp = 0.5 * (Sp + Sp.T)

    ev, V = np.linalg.eigh(Sp)
    order = np.argsort(ev)[::-1]
    ev, V = ev[order], V[:, order]
    rank = int(np.sum(ev > 1e-12))
    Sp_sqrt = V[:, :rank] * np.sqrt(ev[:rank])[None, :]
    Sp_inv_sqrt = (V[:, :rank] / np.sqrt(ev[:rank])[None, :]).T

    if not joint:
        B = B_R.copy()
        if Sigma_obs is not None:
            L_sig = np.linalg.cholesky(0.5 * (Sigma_obs + Sigma_obs.T))
            B_w = np.linalg.solve(L_sig, B)
            s0_w = np.linalg.solve(L_sig, B_R @ p0)
        else:
            B_w = B / sigma
            s0_w = (B_R @ p0) / sigma
        if free_scale:
            u0 = s0_w / np.linalg.norm(s0_w)
            B_w = B_w - np.outer(u0, u0 @ B_w)
    else:
        B = np.vstack([B_R, B_I])
        M = B_R.shape[0]
        if Sigma_obs is not None:
            L_sig = np.linalg.cholesky(0.5 * (Sigma_obs + Sigma_obs.T))
            B_w = np.linalg.solve(L_sig, B)
            # Two independent free scale columns: [B_R p0; 0] and [0; B_I p0]
            S0 = np.zeros((2 * M, 2), dtype=np.float64)
            S0[:M, 0] = B_R @ p0
            S0[M:, 1] = B_I @ p0
            S0_w = np.linalg.solve(L_sig, S0)
        else:
            B_w = B / sigma
            S0_w = np.zeros((2 * M, 2), dtype=np.float64)
            S0_w[:M, 0] = (B_R @ p0) / sigma
            S0_w[M:, 1] = (B_I @ p0) / sigma
        if free_scale:
            Q_orth, _ = np.linalg.qr(S0_w)
            B_w = B_w - Q_orth @ (Q_orth.T @ B_w)

    B_tilde = B_w @ Sp_sqrt
    U, snr, Vt = np.linalg.svd(B_tilde, full_matrices=False)
    proj_W = Vt @ Sp_inv_sqrt
    delta_pi_1std = Sp_sqrt @ Vt.T
    df_eff = float(np.sum((snr ** 2) / (snr ** 2 + 1.0)))
    return {
        "rank": rank,
        "snr": snr,
        "s_raw": snr * sigma if Sigma_obs is None else snr,
        "df_eff": df_eff,
        "U": U,
        "Vt": Vt,
        "proj_W": proj_W,
        "delta_pi_1std": delta_pi_1std,
    }


def analyze_molecular_identifiability(
    B_R_mol: np.ndarray,
    B_I_mol: np.ndarray,
    prior_all: Dict[str, np.ndarray],
    prior_bulk: Dict[str, np.ndarray],
    mol_data: Dict[str, np.ndarray],
    frame_conds: np.ndarray,
    frame_splits: np.ndarray,
    c_emp_bulk: np.ndarray,
    sigma: float,
    Sigma_cal_R: Optional[np.ndarray] = None,
    Sigma_cal_J: Optional[np.ndarray] = None,
) -> Dict:
    """
    Comprehensive molecular identifiability audit:
      1. Prior-whitened SVD (fixed vs free experimental scales a_R, a_IR) under:
         - All-train molecular Dirichlet prior (r = 6), bare and +Sigma_delta
         - All-train empirical frame covariance (r = 6)
         - Bulk-only molecular Dirichlet & empirical covariance + exact d=a conservation (r = 5)
      2. Unwhitened sensitivity along physical disproportionation Mode A & Mode B
         (Delta chi^2 per 1% shift + single-channel SNR required to break near-degeneracy)
      3. Bulk vs. Under-Coordinated feasible simplex ranges t in [t_min, t_max] along Mode A & Mode B!
    """
    pi_frames = mol_data["pi_frames"]
    pi_tr_all = pi_frames[frame_splits == 0]
    pi_tr_bulk = pi_frames[(frame_splits == 0) & (frame_conds == 0)]
    Sigma_emp_all = np.cov(pi_tr_all, rowvar=False)
    p0_emp_all = pi_tr_all.mean(axis=0)
    Sigma_emp_bulk = np.cov(pi_tr_bulk, rowvar=False)
    p0_emp_bulk = pi_tr_bulk.mean(axis=0)

    def _pack(res):
        return {
            "rank": int(res["rank"]),
            "snr": res["snr"].tolist(),
            "df_eff": float(res["df_eff"]),
            "delta_pi_1std_last2": res["delta_pi_1std"][:, -2:].T.tolist(),
        }

    svd_suite = {
        "all_train_dirichlet_r6": {
            "fixed_scale_raman": _pack(_svd_from_cov(B_R_mol, B_I_mol, prior_all["Sigma_p"], prior_all["p0"], sigma, False, False)),
            "free_scale_raman": _pack(_svd_from_cov(B_R_mol, B_I_mol, prior_all["Sigma_p"], prior_all["p0"], sigma, True, False)),
            "fixed_scale_joint": _pack(_svd_from_cov(B_R_mol, B_I_mol, prior_all["Sigma_p"], prior_all["p0"], sigma, False, True)),
            "free_scale_joint": _pack(_svd_from_cov(B_R_mol, B_I_mol, prior_all["Sigma_p"], prior_all["p0"], sigma, True, True)),
        },
        "all_train_empirical_cov_r6": {
            "fixed_scale_raman": _pack(_svd_from_cov(B_R_mol, B_I_mol, Sigma_emp_all, p0_emp_all, sigma, False, False)),
            "free_scale_raman": _pack(_svd_from_cov(B_R_mol, B_I_mol, Sigma_emp_all, p0_emp_all, sigma, True, False)),
            "fixed_scale_joint": _pack(_svd_from_cov(B_R_mol, B_I_mol, Sigma_emp_all, p0_emp_all, sigma, False, True)),
            "free_scale_joint": _pack(_svd_from_cov(B_R_mol, B_I_mol, Sigma_emp_all, p0_emp_all, sigma, True, True)),
        },
        "bulk_conserved_dirichlet_r5": {
            "fixed_scale_raman": _pack(_svd_from_cov(B_R_mol, B_I_mol, prior_bulk["Sigma_p"], prior_bulk["p0"], sigma, False, False, c_emp_bulk)),
            "free_scale_raman": _pack(_svd_from_cov(B_R_mol, B_I_mol, prior_bulk["Sigma_p"], prior_bulk["p0"], sigma, True, False, c_emp_bulk)),
            "fixed_scale_joint": _pack(_svd_from_cov(B_R_mol, B_I_mol, prior_bulk["Sigma_p"], prior_bulk["p0"], sigma, False, True, c_emp_bulk)),
            "free_scale_joint": _pack(_svd_from_cov(B_R_mol, B_I_mol, prior_bulk["Sigma_p"], prior_bulk["p0"], sigma, True, True, c_emp_bulk)),
        },
        "bulk_conserved_empirical_cov_r5": {
            "fixed_scale_raman": _pack(_svd_from_cov(B_R_mol, B_I_mol, Sigma_emp_bulk, p0_emp_bulk, sigma, False, False, c_emp_bulk)),
            "free_scale_raman": _pack(_svd_from_cov(B_R_mol, B_I_mol, Sigma_emp_bulk, p0_emp_bulk, sigma, True, False, c_emp_bulk)),
            "fixed_scale_joint": _pack(_svd_from_cov(B_R_mol, B_I_mol, Sigma_emp_bulk, p0_emp_bulk, sigma, False, True, c_emp_bulk)),
            "free_scale_joint": _pack(_svd_from_cov(B_R_mol, B_I_mol, Sigma_emp_bulk, p0_emp_bulk, sigma, True, True, c_emp_bulk)),
        },
    }
    if Sigma_cal_R is not None and Sigma_cal_J is not None:
        svd_suite["all_train_dirichlet_cal_Sd_r6"] = {
            "fixed_scale_raman": _pack(_svd_from_cov(B_R_mol, B_I_mol, prior_all["Sigma_p"], prior_all["p0"], sigma, False, False, None, Sigma_cal_R)),
            "free_scale_raman": _pack(_svd_from_cov(B_R_mol, B_I_mol, prior_all["Sigma_p"], prior_all["p0"], sigma, True, False, None, Sigma_cal_R)),
            "fixed_scale_joint": _pack(_svd_from_cov(B_R_mol, B_I_mol, prior_all["Sigma_p"], prior_all["p0"], sigma, False, True, None, Sigma_cal_J)),
            "free_scale_joint": _pack(_svd_from_cov(B_R_mol, B_I_mol, prior_all["Sigma_p"], prior_all["p0"], sigma, True, True, None, Sigma_cal_J)),
        }

    # 2. Unwhitened Sensitivity along physical Mode A & Mode B
    unwhitened = {}
    for key, label, v in [
        ("mode_A", "2 DA <-> DDA + Free (0-1a partner-arm correlation)", V_MODE_A),
        ("mode_B", "2 DAA <-> DDAA + AA (2+a partner-arm correlation)", V_MODE_B),
    ]:
        # Convention 1: 1% molecular reaction shift t = 0.01 (Delta f_1don = -2%, Delta Cov = +0.01, ||Delta pi||_1 = 0.04)
        dSR_t1 = B_R_mol @ (0.01 * v)
        dSI_t1 = B_I_mol @ (0.01 * v)
        dchi2_R_t1 = float(np.sum(dSR_t1 ** 2) / (sigma ** 2))
        dchi2_I_t1 = float(np.sum(dSI_t1 ** 2) / (sigma ** 2))
        dchi2_J_t1 = dchi2_R_t1 + dchi2_I_t1
        # Single-channel SNR (= 1 / sigma_req) needed to reach Delta chi^2 = 1.0:
        snr_req_R_t1 = float(1.0 / np.linalg.norm(dSR_t1))
        snr_req_J_t1 = float(1.0 / np.sqrt(np.sum(dSR_t1 ** 2) + np.sum(dSI_t1 ** 2)))
        # Convention 2: 1% shift in single-donor fraction f_1don (t = 0.005, ||Delta pi||_1 = 0.02)
        unwhitened[key] = {
            "reaction": label,
            "v_mol": v.tolist(),
            "M_v_oh": (M_OH_FROM_MOL @ v).tolist(),
            "per_1pct_extent_t001": {
                "delta_f_1don": 0.02,
                "delta_cov_d1d2": 0.01,
                "l1_delta_pi": 0.04,
                "raman_l2_norm": float(np.linalg.norm(dSR_t1)),
                "raman_rmse": float(np.sqrt(np.mean(dSR_t1 ** 2))),
                "raman_dchi2_86ch_at_snr40": dchi2_R_t1,
                "ir_dchi2_86ch_at_snr40": dchi2_I_t1,
                "joint_dchi2_172ch_at_snr40": dchi2_J_t1,
                "snr_req_raman_for_dchi2_1": snr_req_R_t1,
                "snr_req_joint_for_dchi2_1": snr_req_J_t1,
            },
            "per_1pct_f1don_t0005": {
                "delta_f_1don": 0.01,
                "delta_cov_d1d2": 0.005,
                "l1_delta_pi": 0.02,
                "raman_dchi2_86ch_at_snr40": dchi2_R_t1 / 4.0,
                "ir_dchi2_86ch_at_snr40": dchi2_I_t1 / 4.0,
                "joint_dchi2_172ch_at_snr40": dchi2_J_t1 / 4.0,
                "snr_req_raman_for_dchi2_1": 2.0 * snr_req_R_t1,
                "snr_req_joint_for_dchi2_1": 2.0 * snr_req_J_t1,
            },
        }

    # 3. Bulk vs. Under-Coordinated Feasible Simplex Range t in [t_min, t_max]
    def _range_stats(pis: np.ndarray) -> Dict:
        tA_min = -np.minimum(pis[:, 2], pis[:, 6])
        tA_max = 0.5 * pis[:, 4]
        wA = tA_max - tA_min
        tB_min = -np.minimum(pis[:, 0], pis[:, 5])
        tB_max = 0.5 * pis[:, 3]
        wB = tB_max - tB_min
        return {
            "n_ensembles": int(len(pis)),
            "mean_pi": pis.mean(axis=0).tolist(),
            "mean_f_1don": float(np.mean(pis[:, 3] + pis[:, 4])),
            "mean_AA_plus_Free": float(np.mean(pis[:, 5] + pis[:, 6])),
            "mode_A": {
                "t_min_mean": float(np.mean(tA_min)),
                "t_max_mean": float(np.mean(tA_max)),
                "width_t_mean": float(np.mean(wA)),
                "width_t_median": float(np.median(wA)),
                "width_t_p95": float(np.percentile(wA, 95)),
                "width_f1don_mean": float(2.0 * np.mean(wA)),
                "width_f1don_p95": float(2.0 * np.percentile(wA, 95)),
            },
            "mode_B": {
                "t_min_mean": float(np.mean(tB_min)),
                "t_max_mean": float(np.mean(tB_max)),
                "width_t_mean": float(np.mean(wB)),
                "width_t_median": float(np.median(wB)),
                "width_t_p95": float(np.percentile(wB, 95)),
                "width_f1don_mean": float(2.0 * np.mean(wB)),
                "width_f1don_p95": float(2.0 * np.percentile(wB, 95)),
            },
        }

    # Decompose the 711 under-coordinated slab frames into tetrahedral interior core (>4 A from boundary)
    # vs. outer-4 A under-coordinated boundary shell!
    u_fids = np.flatnonzero(frame_conds == 1)
    mfid = mol_data["mol_frame_id"]
    mcls = mol_data["mol_class"]
    mz = mol_data["mol_z"]
    surf_pis, core_pis = [], []
    for f in u_fids:
        m = mfid == f
        zf = mz[m]
        z_lo, z_hi = float(zf.min()), float(zf.max())
        is_outer = (zf < z_lo + 4.0) | (zf > z_hi - 4.0)
        surf_pis.append(np.bincount(mcls[m][is_outer], minlength=K_MOL) / float(is_outer.sum()))
        core_pis.append(np.bincount(mcls[m][~is_outer], minlength=K_MOL) / float((~is_outer).sum()))
    surf_pis = np.asarray(surf_pis)
    core_pis = np.asarray(core_pis)

    # Also isolate ambient-like ordered bulk frames (top quartile DDAA >= 0.59) vs disordered bulk (bottom quartile DDAA <= 0.375)
    pi_bulk_all = pi_frames[frame_conds == 0]
    q25_ddaa, q75_ddaa = np.percentile(pi_bulk_all[:, 0], [25, 75])
    feasible_ranges = {
        "tetrahedral_interior_core_711": _range_stats(core_pis),
        "ordered_bulk_top_quartile": _range_stats(pi_bulk_all[pi_bulk_all[:, 0] >= q75_ddaa]),
        "bulk_library_all_2392": _range_stats(pi_bulk_all),
        "disordered_bulk_bottom_quartile": _range_stats(pi_bulk_all[pi_bulk_all[:, 0] <= q25_ddaa]),
        "undercoord_whole_slab_711": _range_stats(pi_frames[frame_conds == 1]),
        "undercoord_outer_4A_shell_711": _range_stats(surf_pis),
    }
    amp_A = feasible_ranges["undercoord_outer_4A_shell_711"]["mode_A"]["width_t_mean"] / feasible_ranges["tetrahedral_interior_core_711"]["mode_A"]["width_t_mean"]
    amp_B = feasible_ranges["undercoord_outer_4A_shell_711"]["mode_B"]["width_t_mean"] / feasible_ranges["tetrahedral_interior_core_711"]["mode_B"]["width_t_mean"]
    feasible_ranges["amplification_outer_shell_vs_tetrahedral_core"] = {
        "mode_A_ratio": float(amp_A),
        "mode_B_ratio": float(amp_B),
    }

    return {
        "svd_suite": svd_suite,
        "unwhitened_sensitivity": unwhitened,
        "feasible_simplex_ranges": feasible_ranges,
    }


def construct_molecular_near_degenerate_pair(
    B_R_mol: np.ndarray,
    B_I_mol: np.ndarray,
    p0: np.ndarray,
    mol_mean_n_hb: np.ndarray,
    sigma: float,
    max_delta_chi2: float = 1.0,
    min_entry: float = 0.002,
) -> Dict:
    """
    Construct a strictly physical whole-molecule near-degenerate pair pi^(1), pi^(2) in Delta^6
    lying on the disproportionation plane {p0 + t_A v_A + t_B v_B} (100% intramolecular pairing!),
    maximizing contrast in single-donor fraction f_1don & two-arm covariance Cov(d1, d2)
    subject to min(pi) >= min_entry AND 86-channel HOD Raman Delta chi^2 <= max_delta_chi2 (1.0).
    """
    tA_lo = -min(p0[2], p0[6]) + min_entry
    tA_hi = 0.5 * p0[4] - min_entry
    tB_lo = -min(p0[0], p0[5]) + min_entry
    tB_hi = 0.5 * p0[3] - min_entry

    best = None
    for dA in np.linspace(0.0, tA_hi - tA_lo, 121):
        for dB in np.linspace(-(tB_hi - tB_lo), tB_hi - tB_lo, 241):
            dpi = dA * V_MODE_A + dB * V_MODE_B
            dSR = B_R_mol @ dpi
            dchi2_R = float(np.sum(dSR ** 2) / (sigma ** 2))
            if dchi2_R <= max_delta_chi2:
                df1 = abs(2.0 * (dA + dB))
                if best is None or df1 > best[0]:
                    best = (df1, float(dA), float(dB), dchi2_R)

    assert best is not None, "Could not find feasible molecular near-degenerate pair!"
    _, dA, dB, _ = best

    # Anchor pi^(2) on the anti-cooperative side (near realistic low AA/Free boundary) and
    # pi^(1) = pi^(2) + dA*v_A + dB*v_B on the cooperative side, staying inside [t_lo, t_hi]!
    tA_2 = tA_lo
    tA_1 = tA_lo + dA
    if dB >= 0.0:
        tB_2 = tB_lo
        tB_1 = tB_lo + dB
    else:
        tB_2 = tB_hi
        tB_1 = tB_hi + dB

    pi1 = p0 + tA_1 * V_MODE_A + tB_1 * V_MODE_B
    pi2 = p0 + tA_2 * V_MODE_A + tB_2 * V_MODE_B
    assert np.all(pi1 >= min_entry - 1e-9) and np.all(pi2 >= min_entry - 1e-9)
    pi1 /= pi1.sum()
    pi2 /= pi2.sum()

    S_R1, S_R2 = B_R_mol @ pi1, B_R_mol @ pi2
    S_I1, S_I2 = B_I_mol @ pi1, B_I_mol @ pi2
    obs1 = compute_molecular_observables(pi1, mol_mean_n_hb)
    obs2 = compute_molecular_observables(pi2, mol_mean_n_hb)

    raman_rmse = float(np.sqrt(np.mean((S_R1 - S_R2) ** 2)))
    ir_rmse = float(np.sqrt(np.mean((S_I1 - S_I2) ** 2)))
    raman_dchi2 = float(np.sum((S_R1 - S_R2) ** 2) / (sigma ** 2))
    ir_dchi2 = float(np.sum((S_I1 - S_I2) ** 2) / (sigma ** 2))

    # Also verify exact pairing in w_OH = M @ pi
    w1, w2 = M_OH_FROM_MOL @ pi1, M_OH_FROM_MOL @ pi2
    assert w1[3] <= w1[5] + 1e-12 and w1[4] <= w1[6] + 1e-12
    assert w2[3] <= w2[5] + 1e-12 and w2[4] <= w2[6] + 1e-12

    return {
        "pi1": pi1,
        "pi2": pi2,
        "w1_oh": w1,
        "w2_oh": w2,
        "dA": dA,
        "dB": dB,
        "S_Raman_1": S_R1,
        "S_Raman_2": S_R2,
        "S_IR_1": S_I1,
        "S_IR_2": S_I2,
        "raman_rmse": raman_rmse,
        "raman_rmse_over_sigma": float(raman_rmse / sigma),
        "raman_delta_chi2_86ch": raman_dchi2,
        "ir_rmse": ir_rmse,
        "ir_rmse_over_sigma": float(ir_rmse / sigma),
        "ir_delta_chi2_86ch": ir_dchi2,
        "f_1don_1": float(obs1["f_1don"]),
        "f_1don_2": float(obs2["f_1don"]),
        "delta_f_1don": float(abs(obs1["f_1don"] - obs2["f_1don"])),
        "cov_d1d2_1": float(obs1["cov_d1_d2"]),
        "cov_d1d2_2": float(obs2["cov_d1_d2"]),
        "delta_cov_d1d2": float(abs(obs1["cov_d1_d2"] - obs2["cov_d1_d2"])),
        "n_hb_1": float(obs1["n_hb"]),
        "n_hb_2": float(obs2["n_hb"]),
        "delta_n_hb": float(abs(obs1["n_hb"] - obs2["n_hb"])),
        "free_oh_1": float(obs1["f_free"]),
        "free_oh_2": float(obs2["f_free"]),
        "delta_free_oh": float(abs(obs1["f_free"] - obs2["f_free"])),
        "l1_pi_diff": float(np.sum(np.abs(pi1 - pi2))),
    }
