"""
b0_core.io_assign:
Strict pure-water ({H, O} only, zero halide/alkali ions) extxyz loader,
intact molecular H2O validation, contiguous anti-leakage block splitting,
and rigid SPC/E geometry projection for electrostatic map consistency.

Strict ECS naming hygiene:
- train-bulk.xyz    -> cond_tag = 0 ("bulk")
- train-surface.xyz -> cond_tag = 1 ("undercoord", under-coordinated environments)
Both files are MLIP environment libraries (NOT single-T equilibrium ensembles).
"""

from collections import Counter
import os
import re
from typing import Dict, List, Tuple
import numpy as np

COVALENT_CUTOFF_ANG = 1.25
SPCE_R_OH_ANG = 1.0000
SPCE_ANGLE_DEG = 109.47
SPCE_HALF_ANGLE_RAD = 0.5 * np.deg2rad(SPCE_ANGLE_DEG)


def _minimum_image(vec: np.ndarray, box: np.ndarray, pbc_z: bool) -> np.ndarray:
    """Apply minimum-image convention in 3D (bulk) or 2D x-y only (no z-wrap for slabs)."""
    out = vec.copy()
    if pbc_z:
        out -= np.round(out / box) * box
    else:
        out[..., :2] -= np.round(out[..., :2] / box[:2]) * box[:2]
    return out


def project_to_rigid_spce(
    O_pos: np.ndarray,
    H_pos: np.ndarray,
    parent_O: np.ndarray,
    box: np.ndarray,
    pbc_z: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Project each flexible DFT/MLIP H2O molecule onto rigid SPC/E geometry
    (r_OH = 1.0 A, angle_HOH = 109.47 deg), preserving the exact O position,
    the H-O-H molecular plane, and the O-H bisector direction.

    Returns:
      H_rigid_pos : (2*nO, 3) rigid H coordinates in same image frame as O_pos
      u_OH_rigid  : (2*nO, 3) unit O->H vectors for the rigid SPC/E molecule
      mol_h_indices : (nO, 2) indices of the two H atoms belonging to each O
    """
    nO = len(O_pos)
    nH = len(H_pos)
    assert nH == 2 * nO

    # Group H indices per parent O (each O guaranteed to have exactly 2 H)
    order = np.argsort(parent_O, kind="stable")
    mol_h_indices = order.reshape(nO, 2)
    h1_idx = mol_h_indices[:, 0]
    h2_idx = mol_h_indices[:, 1]

    v1 = _minimum_image(H_pos[h1_idx] - O_pos, box, pbc_z=pbc_z)
    v2 = _minimum_image(H_pos[h2_idx] - O_pos, box, pbc_z=pbc_z)
    u1 = v1 / np.linalg.norm(v1, axis=-1, keepdims=True)
    u2 = v2 / np.linalg.norm(v2, axis=-1, keepdims=True)

    # Bisector and in-plane orthogonal unit vector
    bis = u1 + u2
    bis /= np.linalg.norm(bis, axis=-1, keepdims=True)
    perp = u1 - u2
    # Exact Gram-Schmidt orthogonalization against bisector
    perp = perp - np.sum(perp * bis, axis=-1, keepdims=True) * bis
    perp /= np.linalg.norm(perp, axis=-1, keepdims=True)

    c = np.cos(SPCE_HALF_ANGLE_RAD)
    s = np.sin(SPCE_HALF_ANGLE_RAD)
    u1_rig = c * bis + s * perp
    u2_rig = c * bis - s * perp

    u_OH_rigid = np.empty((nH, 3), dtype=np.float64)
    u_OH_rigid[h1_idx] = u1_rig
    u_OH_rigid[h2_idx] = u2_rig

    H_rigid_pos = np.empty((nH, 3), dtype=np.float64)
    H_rigid_pos[h1_idx] = O_pos + SPCE_R_OH_ANG * u1_rig
    H_rigid_pos[h2_idx] = O_pos + SPCE_R_OH_ANG * u2_rig

    return H_rigid_pos, u_OH_rigid, mol_h_indices


def load_strict_pure_water_frames(
    path: str,
    cond_tag: int,
    pbc_z: bool,
    train_frac: float = 0.70,
    buffer_frac: float = 0.05,
) -> Tuple[List[Dict], Dict]:
    """
    Stream-parse extxyz, enforce STRICT {H, O} zero-ion purity and intact
    neutral molecular H2O geometry (2 H per O, r_OH < 1.25 A), and assign
    contiguous anti-leakage block splits (train / buffer / test).
    """
    audit = {
        "file": path,
        "cond_tag": cond_tag,
        "environment_label": "bulk" if cond_tag == 0 else "undercoord",
        "pbc_z": pbc_z,
        "total_frames_scanned": 0,
        "species_composition_counts": Counter(),
        "discarded_ion_or_non_ho_frames": 0,
        "pure_ho_frames": 0,
        "discarded_non_intact_h2o_frames": 0,
        "discarded_duplicate_frames": 0,
        "intact_pure_h2o_frames": 0,
        "intact_oh_bonds": 0,
        "box_L_xy_min_ang": float("inf"),
        "box_L_xy_max_ang": 0.0,
        "box_L_z_min_ang": float("inf"),
        "box_L_z_max_ang": 0.0,
        "split_counts": {"train": 0, "buffer": 0, "test": 0},
    }

    frames: List[Dict] = []
    seen_fingerprints = set()

    with open(path, "r") as f:
        while True:
            line = f.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            n_atoms = int(line)
            header = f.readline().strip()

            sp_list = []
            pos = np.empty((n_atoms, 3), dtype=np.float64)
            species_set = set()
            is_pure = True
            for i in range(n_atoms):
                parts = f.readline().split()
                sym = parts[0]
                species_set.add(sym)
                if sym not in ("H", "O"):
                    is_pure = False
                sp_list.append(sym)
                if is_pure:
                    pos[i, 0] = float(parts[1])
                    pos[i, 1] = float(parts[2])
                    pos[i, 2] = float(parts[3])

            audit["total_frames_scanned"] += 1
            comp_key = ",".join(sorted(species_set))
            audit["species_composition_counts"][comp_key] += 1

            # STRICT ZERO-ION FILTER: reject ANY frame with non-{H, O} species
            if not is_pure or species_set != {"H", "O"}:
                audit["discarded_ion_or_non_ho_frames"] += 1
                continue

            sp = np.array(sp_list)
            O_pos = pos[sp == "O"]
            H_pos = pos[sp == "H"]
            nO, nH = len(O_pos), len(H_pos)
            if nH != 2 * nO:
                audit["discarded_ion_or_non_ho_frames"] += 1
                continue

            audit["pure_ho_frames"] += 1

            m = re.search(r'Lattice="([^"]+)"', header)
            if not m:
                raise ValueError(f"Missing Lattice in frame {audit['total_frames_scanned']}")
            lat = np.array([float(x) for x in m.group(1).split()], dtype=np.float64).reshape(3, 3)
            if np.max(np.abs(lat - np.diag(np.diag(lat)))) > 1e-6:
                raise ValueError(f"Non-orthorhombic lattice encountered: {lat}")
            box = np.diag(lat)

            # Wrap O_pos into primary cell in x,y (and z if pbc_z) so image sums are well-centered
            O_wrapped = O_pos.copy()
            O_wrapped[:, 0] %= box[0]
            O_wrapped[:, 1] %= box[1]
            if pbc_z:
                O_wrapped[:, 2] %= box[2]

            H_wrapped = H_pos.copy()
            H_wrapped[:, 0] %= box[0]
            H_wrapped[:, 1] %= box[1]
            if pbc_z:
                H_wrapped[:, 2] %= box[2]

            # Covalent O-H assignment
            d_HO = _minimum_image(
                H_wrapped[:, None, :] - O_wrapped[None, :, :], box, pbc_z=pbc_z
            )
            dist_HO = np.linalg.norm(d_HO, axis=-1)
            parent_O = np.argmin(dist_HO, axis=1)
            r_OH = dist_HO[np.arange(nH), parent_O]
            h_per_O = np.bincount(parent_O, minlength=nO)

            if not (np.all(h_per_O == 2) and np.all(r_OH < COVALENT_CUTOFF_ANG)):
                audit["discarded_non_intact_h2o_frames"] += 1
                continue

            # Exact geometry deduplication so duplicate MLIP frames cannot leak across train/test
            o_sorted = O_wrapped[np.lexsort((O_wrapped[:, 2], O_wrapped[:, 1], O_wrapped[:, 0]))]
            fp = (
                tuple(np.round(box, 4).tolist()),
                tuple(np.round(o_sorted[:4].ravel(), 3).tolist()),
                tuple(np.round(o_sorted[-4:].ravel(), 3).tolist()),
            )
            if fp in seen_fingerprints:
                audit["discarded_duplicate_frames"] += 1
                continue
            seen_fingerprints.add(fp)

            # Place H atoms in contiguous covalent image next to their parent O
            v_OH = _minimum_image(H_wrapped - O_wrapped[parent_O], box, pbc_z=pbc_z)
            H_contig = O_wrapped[parent_O] + v_OH

            audit["intact_pure_h2o_frames"] += 1
            audit["intact_oh_bonds"] += nH
            audit["box_L_xy_min_ang"] = min(audit["box_L_xy_min_ang"], float(min(box[0], box[1])))
            audit["box_L_xy_max_ang"] = max(audit["box_L_xy_max_ang"], float(max(box[0], box[1])))
            audit["box_L_z_min_ang"] = min(audit["box_L_z_min_ang"], float(box[2]))
            audit["box_L_z_max_ang"] = max(audit["box_L_z_max_ang"], float(box[2]))

            frames.append(
                {
                    "local_idx": len(frames),
                    "cond_tag": cond_tag,
                    "pbc_z": pbc_z,
                    "box": box,
                    "O_pos": O_wrapped,
                    "H_pos": H_contig,
                    "parent_O": parent_O,
                    "r_OH": r_OH,
                }
            )

    # Contiguous anti-leakage block split: [0, n_train) -> train, [n_train, n_train+n_buf) -> buffer, rest -> test
    n_tot = len(frames)
    n_train = int(round(train_frac * n_tot))
    n_buf = int(round(buffer_frac * n_tot))
    for i, fr in enumerate(frames):
        if i < n_train:
            fr["split_tag"] = 0  # train
            audit["split_counts"]["train"] += 1
        elif i < n_train + n_buf:
            fr["split_tag"] = 1  # buffer (excluded from train & test)
            audit["split_counts"]["buffer"] += 1
        else:
            fr["split_tag"] = 2  # test
            audit["split_counts"]["test"] += 1

    audit["species_composition_counts"] = dict(audit["species_composition_counts"])
    return frames, audit
