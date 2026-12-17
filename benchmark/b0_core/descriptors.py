"""
b0_core.descriptors:
Compute per-OH geometric descriptors, Luzar-Chandler H-bond topology motifs (K=7),
and exact whole-molecule charge-neutral SPC/E electric field E_i (in a.u., e / a_0^2)
evaluated on rigid-projected H2O molecules with explicit periodic images
(3D PBC for bulk; 2D x-y PBC with NO z-wrap for under-coordinated environments).
"""

from typing import Dict, List, Tuple
import numpy as np
from .io_assign import _minimum_image, project_to_rigid_spce

BOHR_PER_ANG = 1.0 / 0.529177210903
EV_PER_ANG_PER_AU = 51.42206747632595  # 1 a.u. electric field = 51.422 V/A

# SPC/E point charges (matched to Auer et al. PNAS 2007 / Auer & Skinner JCP 2008 / Gruenbaum et al. JCTC 2013)
Q_O_SPCE = -0.8476
Q_H_SPCE = 0.4238
R_CUT_SPCE_ANG = 7.831  # Exact published whole-molecule cutoff (Auer & Skinner 2008 / Gruenbaum et al. 2013)

# Luzar & Chandler (Nature 1996) H-bond criterion
HB_ROO_CUT_ANG = 3.5
HB_COS_HOO_CUT = float(np.cos(np.deg2rad(30.0)))

# Bulk calibration range for SPC/E electric field map (a.u.)
E_CALIB_MIN_AU = 0.0
E_CALIB_MAX_AU = 0.085

# K=7 per-OH H-bond topology motifs from (this_don, other_don, n_acc)
MOTIF_NAMES = [
    "M1: DDAA (4-HB tetrahedral)",
    "M2: DDAAA (5+ HB over-coord)",
    "M3: DDA (3-HB double-donor)",
    "M4: DAA-don (3+ HB single-donor)",
    "M5: DA-don (1-2 HB single-donor)",
    "M6: Free-AA (free OH, 2+ acc)",
    "M7: Free-lowA (free OH, 0-1 acc)",
]

MOTIF_SHORT = [
    "DDAA",
    "DDAAA",
    "DDA",
    "DAA-don",
    "DA-don",
    "Free-AA",
    "Free-lowA",
]

K_MOTIFS = len(MOTIF_NAMES)


def assign_per_oh_motif(
    this_don: np.ndarray, other_don: np.ndarray, n_acc: np.ndarray
) -> np.ndarray:
    """
    Map per-OH Luzar-Chandler H-bond topology (this_don, other_don, n_acc)
    onto K=7 disjoint, physically interpretable classes covering 100% of OH bonds.
    """
    n = len(this_don)
    m = np.full(n, -1, dtype=np.int32)
    d1 = this_don == 1
    d0 = ~d1
    o1 = other_don == 1
    o0 = ~o1

    m[d1 & o1 & (n_acc == 2)] = 0      # DDAA
    m[d1 & o1 & (n_acc >= 3)] = 1      # DDAAA
    m[d1 & o1 & (n_acc <= 1)] = 2      # DDA (incl. rare DD)
    m[d1 & o0 & (n_acc >= 2)] = 3      # DAA-don (incl. rare DAAA)
    m[d1 & o0 & (n_acc <= 1)] = 4      # DA-don (incl. rare D)
    m[d0 & (n_acc >= 2)] = 5           # Free-AA (free OH on 2+ acceptor O)
    m[d0 & (n_acc <= 1)] = 6           # Free-lowA (free/dangling OH on 0-1 acceptor O)

    assert np.all((m >= 0) & (m < K_MOTIFS)), "Unassigned OH topology encountered!"
    return m


def _compute_spce_electric_field(
    O_pos: np.ndarray,
    H_rigid: np.ndarray,
    u_OH_rigid: np.ndarray,
    mol_h_indices: np.ndarray,
    box: np.ndarray,
    pbc_z: bool,
    r_cut: float = R_CUT_SPCE_ANG,
) -> np.ndarray:
    """
    Compute projected SPC/E electric field E_i (in atomic units, e / a_0^2) at each
    rigid H atom along u_OH_rigid from all OTHER water molecules whose parent O
    lies within whole-molecule cutoff r_cut (using explicit periodic images in x,y
    and in z only when pbc_z=True; strictly NO z-wrap for slabs).
    """
    nO = len(O_pos)
    nH = len(H_rigid)
    nx = max(1, int(np.ceil(r_cut / box[0])))
    ny = max(1, int(np.ceil(r_cut / box[1])))
    nz = max(1, int(np.ceil(r_cut / box[2]))) if pbc_z else 0

    gx = np.arange(-nx, nx + 1) * box[0]
    gy = np.arange(-ny, ny + 1) * box[1]
    gz = np.arange(-nz, nz + 1) * box[2] if pbc_z else np.array([0.0])
    SX, SY, SZ = np.meshgrid(gx, gy, gz, indexing="ij")
    shifts = np.stack([SX.ravel(), SY.ravel(), SZ.ravel()], axis=-1)  # (n_img, 3)

    h1_idx = mol_h_indices[:, 0]
    h2_idx = mol_h_indices[:, 1]

    # Replicate whole molecules across periodic images
    O_img = (O_pos[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    H1_img = (H_rigid[h1_idx][None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    H2_img = (H_rigid[h2_idx][None, :, :] + shifts[:, None, :]).reshape(-1, 3)

    # Whole-molecule cutoff on O_d -> O_image distance (excludes self at distance ~ 0)
    dOO_vec = O_img[None, :, :] - O_pos[:, None, :]
    dOO_sq = np.sum(dOO_vec * dOO_vec, axis=-1)
    mask = (dOO_sq > 1e-10) & (dOO_sq < r_cut * r_cut)
    d_idx, img_idx = np.nonzero(mask)

    if len(d_idx) == 0:
        return np.zeros(nH, dtype=np.float64)

    # Evaluate Coulomb field at both H sites of each donor molecule d_idx
    E_proj = np.zeros(nH, dtype=np.float64)
    O_src = O_img[img_idx]
    H1_src = H1_img[img_idx]
    H2_src = H2_img[img_idx]

    for slot in (0, 1):
        h_tgt = mol_h_indices[d_idx, slot]
        r_h = H_rigid[h_tgt]
        u_h = u_OH_rigid[h_tgt]

        # Vector from source charge to target H: r_h - r_src (in Bohr)
        vO = (r_h - O_src) * BOHR_PER_ANG
        dO = np.linalg.norm(vO, axis=-1)
        eO = Q_O_SPCE * np.sum(u_h * vO, axis=-1) / (dO ** 3)

        vH1 = (r_h - H1_src) * BOHR_PER_ANG
        dH1 = np.linalg.norm(vH1, axis=-1)
        eH1 = Q_H_SPCE * np.sum(u_h * vH1, axis=-1) / (dH1 ** 3)

        vH2 = (r_h - H2_src) * BOHR_PER_ANG
        dH2 = np.linalg.norm(vH2, axis=-1)
        eH2 = Q_H_SPCE * np.sum(u_h * vH2, axis=-1) / (dH2 ** 3)

        E_proj += np.bincount(h_tgt, weights=(eO + eH1 + eH2), minlength=nH)

    return E_proj


def extract_oh_table(frames: List[Dict], r_cut: float = R_CUT_SPCE_ANG) -> Tuple[Dict[str, np.ndarray], Dict]:
    """
    Build the central per-OH cache table across all frames, plus per-frame
    motif composition matrix and anti-leakage nearest-neighbor diagnostics.
    """
    cols = {
        "frame_id": [],
        "cond_tag": [],
        "split_tag": [],
        "E_au": [],
        "r_OH": [],
        "R_OO": [],
        "R_OH_acc": [],
        "theta_OHO": [],
        "this_don": [],
        "other_don": [],
        "n_acc": [],
        "n_hb": [],
        "motif_id": [],
        "z": [],
    }

    frame_meta = []

    for global_fid, fr in enumerate(frames):
        O_pos = fr["O_pos"]
        H_pos = fr["H_pos"]
        parent_O = fr["parent_O"]
        r_OH = fr["r_OH"]
        box = fr["box"]
        pbc_z = fr["pbc_z"]
        nO, nH = len(O_pos), len(H_pos)

        # 1. Luzar-Chandler H-bond topology on ACTUAL DFT/MLIP atomic coordinates
        vOO = _minimum_image(O_pos[None, :, :] - O_pos[:, None, :], box, pbc_z=pbc_z)
        dOO = np.linalg.norm(vOO, axis=-1)
        np.fill_diagonal(dOO, 999.0)

        vOH = H_pos - O_pos[parent_O]  # H_pos is already contiguous with parent O
        uOH = vOH / r_OH[:, None]

        vHO = _minimum_image(O_pos[None, :, :] - H_pos[:, None, :], box, pbc_z=pbc_z)
        dHO = np.linalg.norm(vHO, axis=-1)
        dHO[np.arange(nH), parent_O] = 999.0

        dOO_h = dOO[parent_O]
        vOO_h = vOO[parent_O]
        cos_HOO = np.clip(
            np.sum(uOH[:, None, :] * vOO_h, axis=-1) / np.maximum(dOO_h, 1e-8),
            -1.0,
            1.0,
        )
        is_hb = (dOO_h < HB_ROO_CUT_ANG) & (cos_HOO > HB_COS_HOO_CUT)

        this_don = (is_hb.sum(axis=1) > 0).astype(np.int32)
        n_don_O = np.bincount(parent_O, weights=this_don, minlength=nO).astype(np.int32)
        other_don = n_don_O[parent_O] - this_don
        n_acc_O = is_hb.sum(axis=0).astype(np.int32)
        n_acc_h = n_acc_O[parent_O]
        n_hb_h = (n_don_O + n_acc_O)[parent_O]

        # Nearest intermolecular acceptor O to H (for Mikenda mismatched operator in B0c)
        near_Oa = np.argmin(dHO, axis=1)
        R_OH_acc = dHO[np.arange(nH), near_Oa]
        R_OO_acc = dOO[parent_O, near_Oa]
        v_H_Oa = vHO[np.arange(nH), near_Oa] / np.maximum(R_OH_acc[:, None], 1e-8)
        theta_OHO = np.rad2deg(
            np.arccos(np.clip(np.sum((-uOH) * v_H_Oa, axis=-1), -1.0, 1.0))
        )

        # 2. Rigid SPC/E projection + exact whole-molecule periodic-image electric field
        H_rigid, u_OH_rigid, mol_h_indices = project_to_rigid_spce(
            O_pos, H_pos, parent_O, box, pbc_z=pbc_z
        )
        E_au = _compute_spce_electric_field(
            O_pos, H_rigid, u_OH_rigid, mol_h_indices, box, pbc_z=pbc_z, r_cut=r_cut
        )

        # 3. Assign per-OH H-bond topology motif
        motif_id = assign_per_oh_motif(this_don, other_don, n_acc_h)

        # Store per-OH entries
        cols["frame_id"].append(np.full(nH, global_fid, dtype=np.int32))
        cols["cond_tag"].append(np.full(nH, fr["cond_tag"], dtype=np.int8))
        cols["split_tag"].append(np.full(nH, fr["split_tag"], dtype=np.int8))
        cols["E_au"].append(E_au.astype(np.float32))
        cols["r_OH"].append(r_OH.astype(np.float32))
        cols["R_OO"].append(R_OO_acc.astype(np.float32))
        cols["R_OH_acc"].append(R_OH_acc.astype(np.float32))
        cols["theta_OHO"].append(theta_OHO.astype(np.float32))
        cols["this_don"].append(this_don.astype(np.int8))
        cols["other_don"].append(other_don.astype(np.int8))
        cols["n_acc"].append(n_acc_h.astype(np.int8))
        cols["n_hb"].append(n_hb_h.astype(np.int8))
        cols["motif_id"].append(motif_id.astype(np.int8))
        cols["z"].append(O_pos[parent_O, 2].astype(np.float32))

        comp = np.bincount(motif_id, minlength=K_MOTIFS).astype(np.float64) / nH
        frame_meta.append(
            {
                "frame_id": global_fid,
                "cond_tag": int(fr["cond_tag"]),
                "split_tag": int(fr["split_tag"]),
                "n_oh": int(nH),
                "comp": comp,
                "mean_E": float(E_au.mean()),
                "std_E": float(E_au.std()),
                "mean_n_hb": float(n_hb_h.mean()),
            }
        )

    table = {k: np.concatenate(v) for k, v in cols.items()}

    # Compute extrapolation statistics for E_au outside bulk calibration range [0, 0.085] a.u.
    E_all = table["E_au"]
    cond_all = table["cond_tag"]
    out_range = (E_all < E_CALIB_MIN_AU) | (E_all > E_CALIB_MAX_AU)
    extrap_stats = {
        "calib_range_au": [E_CALIB_MIN_AU, E_CALIB_MAX_AU],
        "overall_out_of_range_frac": float(np.mean(out_range)),
        "bulk_out_of_range_frac": float(np.mean(out_range[cond_all == 0])),
        "undercoord_out_of_range_frac": float(np.mean(out_range[cond_all == 1])),
        "low_E_neg_frac": float(np.mean(E_all < E_CALIB_MIN_AU)),
        "high_E_gt_0085_frac": float(np.mean(E_all > E_CALIB_MAX_AU)),
        "free_oh_out_of_range_frac": float(np.mean(out_range[table["this_don"] == 0])),
    }

    # Anti-leakage nearest-neighbor descriptor distance check between contiguous train & test blocks
    # Frame descriptor vector: [7 motif fractions, mean_E*10, std_E*10, mean_n_hb/4]
    def _feat(m_list):
        return np.array(
            [
                np.concatenate([m["comp"], [m["mean_E"] * 10.0, m["std_E"] * 10.0, m["mean_n_hb"] / 4.0]])
                for m in m_list
            ],
            dtype=np.float64,
        )

    leakage_check = {}
    for cname, ctag in [("bulk", 0), ("undercoord", 1)]:
        tr_m = [m for m in frame_meta if m["cond_tag"] == ctag and m["split_tag"] == 0]
        te_m = [m for m in frame_meta if m["cond_tag"] == ctag and m["split_tag"] == 2]
        X_tr = _feat(tr_m)
        X_te = _feat(te_m)
        # Consecutive-frame distance inside train (measures temporal autocorrelation)
        consec_d = np.linalg.norm(X_tr[1:] - X_tr[:-1], axis=1)
        # Test-to-train nearest neighbor distance
        D_te_tr = np.linalg.norm(X_te[:, None, :] - X_tr[None, :, :], axis=-1)
        nn_te_tr = D_te_tr.min(axis=1)
        # Leave-one-out train-to-train NN distance (excluding immediate +/-10 neighbors)
        D_tr_tr = np.linalg.norm(X_tr[:, None, :] - X_tr[None, :, :], axis=-1)
        idx = np.arange(len(X_tr))
        D_tr_tr[np.abs(idx[:, None] - idx[None, :]) <= 10] = 999.0
        nn_tr_nonlocal = D_tr_tr.min(axis=1)
        leakage_check[cname] = {
            "n_train_frames": len(tr_m),
            "n_test_frames": len(te_m),
            "median_consecutive_train_dist": float(np.median(consec_d)),
            "median_train_nonlocal_nn_dist": float(np.median(nn_tr_nonlocal)),
            "median_test_to_train_nn_dist": float(np.median(nn_te_tr)),
            "min_test_to_train_nn_dist": float(np.min(nn_te_tr)),
            "ratio_test_nn_to_consec": float(np.median(nn_te_tr) / max(np.median(consec_d), 1e-8)),
        }

    # Pack frame compositions for empirical prior construction
    frame_comps = np.array([m["comp"] for m in frame_meta], dtype=np.float64)
    frame_conds = np.array([m["cond_tag"] for m in frame_meta], dtype=np.int8)
    frame_splits = np.array([m["split_tag"] for m in frame_meta], dtype=np.int8)
    frame_ids = np.array([m["frame_id"] for m in frame_meta], dtype=np.int32)

    diagnostics = {
        "extrapolation_stats": extrap_stats,
        "anti_leakage_block_split": leakage_check,
        "frame_comps": frame_comps,
        "frame_conds": frame_conds,
        "frame_splits": frame_splits,
        "frame_ids": frame_ids,
    }
    return table, diagnostics
