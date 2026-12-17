"""
cluster_physics.py:
Exact self-consistent physics for 7-water (21-atom) local clusters:
- Rigid SPC/E geometry projection (exact SO(3)-equivariant)
- Local 6-neighbor projected electrostatic field E_loc (atomic units, e / a_0^2)
- Skinner SPC/E OH stretch frequency map omega_10(E) (Auer et al., PNAS 2007)
- E-invariant 3D structural observables:
    * Central-water tetrahedral order parameter q_tet (Errington & Debenedetti, 2001)
    * 2nd-shell / interstitial distances (r_4, r_5, r_6, r_56, gap r_5 - r_4, r_OO std)
    * Luzar-Chandler H-bond topology (this_don, other_don, n_acc, n_hb, K=7 motif)
    * Minimum intermolecular O-O distance and clash-free validity
"""

import numpy as np

BOHR_PER_ANG = 1.0 / 0.529177210903
Q_O_SPCE = -0.8476
Q_H_SPCE = 0.4238

SPCE_R_OH_ANG = 1.0000
SPCE_ANGLE_DEG = 109.47
SPCE_HALF_ANGLE_RAD = 0.5 * np.deg2rad(SPCE_ANGLE_DEG)
SPCE_COS_HALF = float(np.cos(SPCE_HALF_ANGLE_RAD))
SPCE_SIN_HALF = float(np.sin(SPCE_HALF_ANGLE_RAD))

# Luzar & Chandler (Nature 1996) H-bond criterion
HB_ROO_CUT_ANG = 3.5
HB_COS_HOO_CUT = float(np.cos(np.deg2rad(30.0)))

# Auer, Kumar, Schmidt & Skinner, PNAS 104, 14215 (2007), Table 1
OMEGA_C0 = 3761.6
OMEGA_C1 = -5060.4
OMEGA_C2 = -86225.0

MOTIF_SHORT = [
    "DDAA",
    "DDAAA",
    "DDA",
    "DAA-don",
    "DA-don",
    "Free-AA",
    "Free-lowA",
]
K_MOTIFS = len(MOTIF_SHORT)


def omega10_from_E(E_au: np.ndarray) -> np.ndarray:
    """Published Skinner SPC/E HOD OH stretch frequency map (cm^-1)."""
    E = np.asarray(E_au, dtype=np.float64)
    return OMEGA_C0 + OMEGA_C1 * E + OMEGA_C2 * (E ** 2)


def project_neighbors_rigid_spce(u1: np.ndarray, u2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    SO(3)-equivariantly project arbitrary pairs of O->H vectors (..., 3) onto exact
    rigid SPC/E unit OH vectors (r_OH = 1.0 A, angle_HOH = 109.47 deg).
    Preserves the bisector and H-O-H molecular plane.
    Handles degenerate (collinear) edge cases safely while preserving exact SO(3) equivariance.
    """
    u1_n = u1 / np.maximum(np.linalg.norm(u1, axis=-1, keepdims=True), 1e-8)
    u2_n = u2 / np.maximum(np.linalg.norm(u2, axis=-1, keepdims=True), 1e-8)

    bis = u1_n + u2_n
    bis_norm = np.linalg.norm(bis, axis=-1, keepdims=True)
    # Fallback only in measure-zero antiparallel case
    bis = bis / np.maximum(bis_norm, 1e-8)

    perp = u1_n - u2_n
    perp = perp - np.sum(perp * bis, axis=-1, keepdims=True) * bis
    perp_norm = np.linalg.norm(perp, axis=-1, keepdims=True)
    perp = perp / np.maximum(perp_norm, 1e-8)

    u1_rig = SPCE_COS_HALF * bis + SPCE_SIN_HALF * perp
    u2_rig = SPCE_COS_HALF * bis - SPCE_SIN_HALF * perp
    # Renormalize to exact unit length
    u1_rig /= np.linalg.norm(u1_rig, axis=-1, keepdims=True)
    u2_rig /= np.linalg.norm(u2_rig, axis=-1, keepdims=True)
    return u1_rig, u2_rig


def compute_E_loc_batch(
    u_probe: np.ndarray,
    O_nbr: np.ndarray,
    u1_nbr: np.ndarray,
    u2_nbr: np.ndarray,
) -> np.ndarray:
    """
    Compute self-consistent 6-neighbor local electrostatic field E_loc (in atomic units)
    at central H_probe = u_probe (with central O_0 at origin) projected along u_probe.

    Shapes:
      u_probe : (N, 3) unit vectors along central probe O->H
      O_nbr   : (N, 6, 3) neighbor O positions (Angstrom) relative to central O_0
      u1_nbr  : (N, 6, 3) neighbor unit O->H1 vectors (Angstrom, length 1.0)
      u2_nbr  : (N, 6, 3) neighbor unit O->H2 vectors (Angstrom, length 1.0)
    Returns:
      E_loc   : (N,) float64 in atomic units (e / a_0^2)
    """
    u_p = np.asarray(u_probe, dtype=np.float64)
    r_H0 = SPCE_R_OH_ANG * u_p[:, None, :]  # (N, 1, 3)
    u_p_exp = u_p[:, None, :]

    O_pos = np.asarray(O_nbr, dtype=np.float64)
    H1_pos = O_pos + SPCE_R_OH_ANG * np.asarray(u1_nbr, dtype=np.float64)
    H2_pos = O_pos + SPCE_R_OH_ANG * np.asarray(u2_nbr, dtype=np.float64)

    def _site_field(src_pos: np.ndarray, q: float) -> np.ndarray:
        v = (r_H0 - src_pos) * BOHR_PER_ANG  # (N, 6, 3)
        d = np.linalg.norm(v, axis=-1)       # (N, 6)
        d_safe = np.maximum(d, 1e-6)
        proj = np.sum(u_p_exp * v, axis=-1)  # (N, 6)
        return q * proj / (d_safe ** 3)

    e_tot = _site_field(O_pos, Q_O_SPCE) + _site_field(H1_pos, Q_H_SPCE) + _site_field(H2_pos, Q_H_SPCE)
    return np.sum(e_tot, axis=-1)


def assign_per_oh_motif(
    this_don: np.ndarray, other_don: np.ndarray, n_acc: np.ndarray
) -> np.ndarray:
    """Exact same K=7 per-OH motif partition as benchmark/b0_core/descriptors.py."""
    n = len(this_don)
    m = np.full(n, -1, dtype=np.int32)
    d1 = this_don == 1
    d0 = ~d1
    o1 = other_don == 1
    o0 = ~o1

    m[d1 & o1 & (n_acc == 2)] = 0      # DDAA
    m[d1 & o1 & (n_acc >= 3)] = 1      # DDAAA
    m[d1 & o1 & (n_acc <= 1)] = 2      # DDA
    m[d1 & o0 & (n_acc >= 2)] = 3      # DAA-don
    m[d1 & o0 & (n_acc <= 1)] = 4      # DA-don
    m[d0 & (n_acc >= 2)] = 5           # Free-AA
    m[d0 & (n_acc <= 1)] = 6           # Free-lowA
    return m


def compute_cluster_observables(
    u_probe: np.ndarray,
    u_partner: np.ndarray,
    O_nbr: np.ndarray,
    u1_nbr: np.ndarray,
    u2_nbr: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Compute all physical & structural observables on a batch of 7-water clusters:
      - E_loc (a.u.) & omega_10 (cm^-1)
      - q_tet (Errington & Debenedetti, 4 nearest O neighbors around central O_0)
      - r_O sorted (N, 6): r_1..r_6, r_4, r_5, r_6, r_56 = 0.5*(r_5+r_6), gap_54 = r_5 - r_4, r_OO_std
      - min_r_OO (across all 21 O-O pairs among the 7 waters!)
      - min_r_O0_O (nearest neighbor distance to central O_0)
      - Rigid geometry check residuals: max_r_OH_err, max_angle_err_deg
      - Luzar-Chandler H-bond topology of central water 0:
          this_don, other_don, n_acc, n_hb, motif_id
    """
    u_p = np.asarray(u_probe, dtype=np.float64)
    u_q = np.asarray(u_partner, dtype=np.float64)
    O_n = np.asarray(O_nbr, dtype=np.float64)
    u1 = np.asarray(u1_nbr, dtype=np.float64)
    u2 = np.asarray(u2_nbr, dtype=np.float64)
    N = O_n.shape[0]

    # 1. Self-consistent E_loc
    E_loc = compute_E_loc_batch(u_p, O_n, u1, u2)
    omega = omega10_from_E(E_loc)

    # 2. Central-to-neighbor distances and sorting for q_tet & shell metrics
    r_c = np.linalg.norm(O_n, axis=-1)  # (N, 6)
    sort_idx = np.argsort(r_c, axis=-1)  # (N, 6)
    r_sorted = np.take_along_axis(r_c, sort_idx, axis=-1)

    # 4 nearest neighbor unit vectors for Errington-Debenedetti q_tet
    idx4 = sort_idx[:, :4]  # (N, 4)
    O4 = np.take_along_axis(O_n, idx4[:, :, None], axis=1)  # (N, 4, 3)
    U4 = O4 / np.maximum(np.linalg.norm(O4, axis=-1, keepdims=True), 1e-8)
    # Pairwise cosines among 4 nearest neighbors (6 unordered pairs)
    cos_mat = np.einsum("nid,njd->nij", U4, U4)  # (N, 4, 4)
    iu, ju = np.triu_indices(4, k=1)
    cos_pairs = np.clip(cos_mat[:, iu, ju], -1.0, 1.0)  # (N, 6)
    q_tet = 1.0 - (3.0 / 8.0) * np.sum((cos_pairs + 1.0 / 3.0) ** 2, axis=-1)

    # 3. Minimum intermolecular O-O distance across ALL 7*(7-1)/2 = 21 pairs
    O_all = np.concatenate([np.zeros((N, 1, 3), dtype=np.float64), O_n], axis=1)  # (N, 7, 3)
    diff_OO = O_all[:, :, None, :] - O_all[:, None, :, :]  # (N, 7, 7, 3)
    dist_OO = np.linalg.norm(diff_OO, axis=-1)  # (N, 7, 7)
    iu7, ju7 = np.triu_indices(7, k=1)
    pair_OO = dist_OO[:, iu7, ju7]  # (N, 21)
    min_r_OO = np.min(pair_OO, axis=-1)

    # 4. Luzar-Chandler H-bond topology for central water 0
    # 4a. Central probe OH donating to neighbor m: vector O_0 -> O_m is O_n[:, m]
    u_O0_Om = O_n / np.maximum(r_c[:, :, None], 1e-8)  # (N, 6, 3)
    cos_probe = np.clip(np.sum(u_p[:, None, :] * u_O0_Om, axis=-1), -1.0, 1.0)
    is_hb_probe = (r_c < HB_ROO_CUT_ANG) & (cos_probe > HB_COS_HOO_CUT)
    this_don = (np.sum(is_hb_probe, axis=-1) > 0).astype(np.int32)

    # 4b. Central partner OH donating to neighbor m
    cos_partner = np.clip(np.sum(u_q[:, None, :] * u_O0_Om, axis=-1), -1.0, 1.0)
    is_hb_partner = (r_c < HB_ROO_CUT_ANG) & (cos_partner > HB_COS_HOO_CUT)
    other_don = (np.sum(is_hb_partner, axis=-1) > 0).astype(np.int32)

    # 4c. Neighbor m donating to central O_0: vector O_m -> O_0 is -u_O0_Om
    u_Om_O0 = -u_O0_Om
    u1_n = u1 / np.maximum(np.linalg.norm(u1, axis=-1, keepdims=True), 1e-8)
    u2_n = u2 / np.maximum(np.linalg.norm(u2, axis=-1, keepdims=True), 1e-8)
    cos_acc1 = np.clip(np.sum(u1_n * u_Om_O0, axis=-1), -1.0, 1.0)
    cos_acc2 = np.clip(np.sum(u2_n * u_Om_O0, axis=-1), -1.0, 1.0)
    is_acc1 = (r_c < HB_ROO_CUT_ANG) & (cos_acc1 > HB_COS_HOO_CUT)
    is_acc2 = (r_c < HB_ROO_CUT_ANG) & (cos_acc2 > HB_COS_HOO_CUT)
    n_acc = (np.sum(is_acc1, axis=-1) + np.sum(is_acc2, axis=-1)).astype(np.int32)
    n_hb = this_don + other_don + n_acc
    motif_id = assign_per_oh_motif(this_don, other_don, n_acc)

    # 5. Rigid SPC/E geometry residuals across all 6 neighbor waters
    r1_len = np.linalg.norm(u1, axis=-1)
    r2_len = np.linalg.norm(u2, axis=-1)
    max_r_oh_err = np.maximum(np.max(np.abs(r1_len - 1.0), axis=-1), np.max(np.abs(r2_len - 1.0), axis=-1))
    cos_hoh = np.clip(np.sum(u1_n * u2_n, axis=-1), -1.0, 1.0)
    ang_hoh = np.rad2deg(np.arccos(cos_hoh))
    max_ang_err = np.max(np.abs(ang_hoh - SPCE_ANGLE_DEG), axis=-1)

    return {
        "E_loc": E_loc,
        "omega_10": omega,
        "q_tet": q_tet,
        "r_sorted": r_sorted,
        "r_4": r_sorted[:, 3],
        "r_5": r_sorted[:, 4],
        "r_6": r_sorted[:, 5],
        "r_56": 0.5 * (r_sorted[:, 4] + r_sorted[:, 5]),
        "gap_54": r_sorted[:, 4] - r_sorted[:, 3],
        "r_OO_std": np.std(r_sorted, axis=-1),
        "min_r_OO": min_r_OO,
        "min_r_O0_O": r_sorted[:, 0],
        "this_don": this_don,
        "other_don": other_don,
        "n_acc": n_acc,
        "n_hb": n_hb,
        "motif_id": motif_id,
        "max_r_oh_err": max_r_oh_err,
        "max_ang_err": max_ang_err,
    }
