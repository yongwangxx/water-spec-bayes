#!/usr/bin/env python3
"""
Unified Audited EIG + 40-Replicate Held-Out Disjoint Molecule Recovery on M_9
at ONE consistent model-error scale tau = 0.015 (with [0.01, 0.04] whiskers for EIG)!
Outputs `rerun_outputs/eig_c1_c2_unified.{json,npz}` (the shipped copies next to this script are not modified):
  - All 5 candidate follow-on measurements (HOD IR, THz |n_D-n_A|, THz P(n_D!=n_A), x_H=0.20 H2O/D2O, 2D-IR Cov(d1,d2))
  - Exact fixed-weak-subspace EIG (Modes A+B total, plus individual Mode A 1D EIG and Mode B 1D EIG for honest A/B badges!)
  - All 5 rows evaluated on 40 disjoint held-out `test_mol` replicates of Water A (f_1don = 22.6%) and Water B (f_1don = 31.4%)
    under calibrated Sigma_delta^(M9), recording posterior medians, 5th/95th percentiles, width, coverage, and cross-truth exclusion rate!
"""
import json
import os
import sys
import time
import warnings
import numpy as np
from sklearn.covariance import LedoitWolf

warnings.filterwarnings("ignore", category=RuntimeWarning)
BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BENCH_DIR, "rerun_outputs")
sys.path.insert(0, BENCH_DIR)

import b0_core.forward_operator as bf
import b0_core.molecular as bm
import b0_core.posterior_samplers as bp


def coupled_h2o_oscillators(E1, E2):
    w1, Ir1, Ii1 = bf.evaluate_skinner_spce(E1)
    w2, Ir2, Ii2 = bf.evaluate_skinner_spce(E2)
    a_r1, a_r2 = np.sqrt(Ir1), np.sqrt(Ir2)
    a_i1, a_i2 = np.sqrt(Ii1), np.sqrt(Ii2)
    x1 = 0.19285 - 1.7261e-5 * w1
    x2 = 0.19285 - 1.7261e-5 * w2
    p1 = 1.611 + 5.893e-4 * w1
    p2 = 1.611 + 5.893e-4 * w2
    kap = (-1789.0 + 23852.0 * (E1 + E2)) * x1 * x2 - 1.966 * p1 * p2
    avg_w = 0.5 * (w1 + w2)
    half_dw = 0.5 * (w1 - w2)
    rad = np.sqrt(half_dw ** 2 + kap ** 2)
    lam_m, lam_p = avg_w - rad, avg_w + rad
    phi = 0.5 * np.arctan2(2.0 * kap, w1 - w2)
    cp1, cp2 = np.cos(phi), np.sin(phi)
    cm1, cm2 = -np.sin(phi), np.cos(phi)
    COS_HOH = -1.0 / 3.0
    Ir_m = (cm1 * a_r1 + cm2 * a_r2) ** 2
    Ir_p = (cp1 * a_r1 + cp2 * a_r2) ** 2
    Ii_m = (cm1 * a_i1) ** 2 + (cm2 * a_i2) ** 2 + 2.0 * (cm1 * a_i1) * (cm2 * a_i2) * COS_HOH
    Ii_p = (cp1 * a_i1) ** 2 + (cp2 * a_i2) ** 2 + 2.0 * (cp1 * a_i1) * (cp2 * a_i2) * COS_HOH
    return lam_m, lam_p, Ir_m, Ir_p, Ii_m, Ii_p, kap


def main():
    t0 = time.time()
    d = dict(np.load(os.path.join(BENCH_DIR, "oh_table.npz"), allow_pickle=True))
    pc_shipped = dict(np.load(os.path.join(BENCH_DIR, "plot_cache.npz"), allow_pickle=True))
    mol = bm.assign_molecular_topology(d, d["frame_ids"])
    grid, G, dw = bf.make_spectral_grid()
    M = len(grid)
    SIGMA = 0.025
    X_H = 0.20
    TAU_MAIN = 0.015
    TAU_GRID = [0.04, 0.02, 0.015, 0.01]

    oh_pairs = mol["oh_pairs"]
    train_oh = d["split_tag"] == 0
    mcls_oh = mol["mol_id_oh"]
    don_oh = d["this_don"] == 1
    sub9_id = np.full(len(don_oh), -1, dtype=np.int32)
    sub9_id[mcls_oh == 0] = 0
    sub9_id[mcls_oh == 1] = 1
    sub9_id[mcls_oh == 2] = 2
    sub9_id[(mcls_oh == 3) & don_oh] = 3
    sub9_id[(mcls_oh == 3) & (~don_oh)] = 4
    sub9_id[(mcls_oh == 4) & don_oh] = 5
    sub9_id[(mcls_oh == 4) & (~don_oh)] = 6
    sub9_id[mcls_oh == 5] = 7
    sub9_id[mcls_oh == 6] = 8

    M9 = np.zeros((9, 7), dtype=np.float64)
    M9[0, 0] = 1.0; M9[1, 1] = 1.0; M9[2, 2] = 1.0
    M9[3, 3] = 0.5; M9[4, 3] = 0.5
    M9[5, 4] = 0.5; M9[6, 4] = 0.5
    M9[7, 5] = 1.0; M9[8, 6] = 1.0

    # Use M9 native normalization scale
    w_tr_all, Ir_tr_all, Ii_tr_all = bf.evaluate_skinner_spce(d["E_au"][train_oh])
    BR_raw0 = np.column_stack([bf.broaden_oscillators(w_tr_all[mcls_oh[train_oh] == j], Ir_tr_all[mcls_oh[train_oh] == j], grid, G, dw) for j in range(7)])
    BI_raw0 = np.column_stack([bf.broaden_oscillators(w_tr_all[mcls_oh[train_oh] == j], Ii_tr_all[mcls_oh[train_oh] == j], grid, G, dw) for j in range(7)])
    cnts0 = np.array([(mcls_oh[train_oh] == j).sum() // 2 for j in range(7)], dtype=float)
    w_ref0 = cnts0 / cnts0.sum()
    scale_R = float(np.max(BR_raw0 @ w_ref0))
    scale_I = float(np.max(BI_raw0 @ w_ref0))

    def build_all_bases(mol_mask):
        oh_idx = oh_pairs[mol_mask].ravel()
        w_oh, Ir_oh, Ii_oh = bf.evaluate_skinner_spce(d["E_au"][oh_idx])
        s9 = sub9_id[oh_idx]
        Bsub_R, Bsub_I = np.zeros((M, 9)), np.zeros((M, 9))
        for k in range(9):
            m = s9 == k
            Bsub_R[:, k] = bf.broaden_oscillators(w_oh[m], Ir_oh[m], grid, G, dw) / scale_R
            Bsub_I[:, k] = bf.broaden_oscillators(w_oh[m], Ii_oh[m], grid, G, dw) / scale_I
        B9_R, B9_I = Bsub_R @ M9, Bsub_I @ M9
        pm = oh_pairs[mol_mask]
        cm = mol["mol_class"][mol_mask]
        lm, lp, Irm, Irp, Iim, Iip, _ = coupled_h2o_oscillators(d["E_au"][pm[:, 0]], d["E_au"][pm[:, 1]])
        BH2O_R, BH2O_I = np.zeros((M, 7)), np.zeros((M, 7))
        for j in range(7):
            jm = cm == j
            BH2O_R[:, j] = bf.broaden_oscillators(np.concatenate([lm[jm], lp[jm]]), np.concatenate([Irm[jm], Irp[jm]]), grid, G, dw) / scale_R
            BH2O_I[:, j] = bf.broaden_oscillators(np.concatenate([lm[jm], lp[jm]]), np.concatenate([Iim[jm], Iip[jm]]), grid, G, dw) / scale_I
        return B9_R, B9_I, (1.0 - X_H) * B9_R + X_H * BH2O_R, (1.0 - X_H) * B9_I + X_H * BH2O_I

    mol_tr = mol["mol_split"] == 0
    mol_te = mol["mol_split"] == 2
    B9_R, B9_I, Biso_R, Biso_I = build_all_bases(mol_tr)

    tr_f = d["frame_splits"] == 0
    prior = bp.fit_empirical_dirichlet_prior(mol["pi_frames"][tr_f], d["frame_conds"][tr_f], mol["n_mol_per_frame"][tr_f], min_alpha=0.25)
    alpha, p0 = prior["alpha"], prior["p0"]

    def synth_4ch_disjoint(mol_pool_mask, pi_targets, n_mol=12500, seed=0):
        rng_s = np.random.default_rng(seed)
        pool_idx = np.flatnonzero(mol_pool_mask)
        pool_cls = mol["mol_class"][pool_idx]
        by_cls = [pool_idx[pool_cls == j] for j in range(7)]
        N = len(pi_targets)
        Y_clean = np.zeros((N, 4 * M))
        pi_emp = np.zeros((N, 7))
        for i in range(N):
            cnts = rng_s.multinomial(n_mol, pi_targets[i])
            pi_emp[i] = cnts / float(n_mol)
            chosen = np.concatenate([rng_s.choice(by_cls[j], size=cnts[j], replace=True) for j in range(7) if cnts[j] > 0])
            pm = oh_pairs[chosen]
            E1, E2 = d["E_au"][pm[:, 0]], d["E_au"][pm[:, 1]]
            wh, Irh, Iih = bf.evaluate_skinner_spce(np.concatenate([E1, E2]))
            s_hod_r = bf.broaden_oscillators(wh, Irh, grid, G, dw) / scale_R
            s_hod_i = bf.broaden_oscillators(wh, Iih, grid, G, dw) / scale_I
            l_m, l_p, Irm, Irp, Iim, Iip, _ = coupled_h2o_oscillators(E1, E2)
            wc = np.concatenate([l_m, l_p])
            s_h2o_r = bf.broaden_oscillators(wc, np.concatenate([Irm, Irp]), grid, G, dw) / scale_R
            s_h2o_i = bf.broaden_oscillators(wc, np.concatenate([Iim, Iip]), grid, G, dw) / scale_I
            Y_clean[i] = np.concatenate([s_hod_r, s_hod_i, (1.0 - X_H) * s_hod_r + X_H * s_h2o_r, (1.0 - X_H) * s_hod_i + X_H * s_h2o_i])
        return Y_clean, pi_emp

    fids_mol = mol["mol_frame_id"]
    tr_b = np.array_split(np.unique(d["frame_id"][train_oh & (d["cond_tag"] == 0)]), 4)
    tr_u = np.array_split(np.unique(d["frame_id"][train_oh & (d["cond_tag"] == 1)]), 4)
    chunks = [np.concatenate([tr_b[g], tr_u[g]]) for g in range(4)]
    rng_sd = np.random.default_rng(2076)
    res4 = []
    for g in range(4):
        vm = mol_tr & np.isin(fids_mol, chunks[g])
        fm = mol_tr & (~vm)
        b9r, b9i, bisor, bisoi = build_all_bases(fm)
        B4_f = np.vstack([b9r, b9i, bisor, bisoi])
        pi_s = rng_sd.dirichlet(alpha, size=200)
        Y_v, pi_e = synth_4ch_disjoint(vm, pi_s, n_mol=12500, seed=3000 + g)
        res4.append(Y_v - pi_e @ B4_f.T)
    R4 = np.vstack(res4)
    S_lw4 = LedoitWolf(assume_centered=True).fit(R4).covariance_
    Sd4 = (4.0 / 3.0) * (0.90 * S_lw4 + 0.10 * np.diag(np.diag(S_lw4)))
    Sd4 = 0.5 * (Sd4 + Sd4.T)

    Sig_base = (SIGMA ** 2) * np.eye(M) + Sd4[:M, :M]
    Sp_sqrt = prior["Sigma_p_sqrt"]  # 7 x 6 (maps 6D whitened z -> 7D delta_pi)
    Sp_pinv_sqrt = np.linalg.pinv(Sp_sqrt)  # 6 x 7 (maps 7D reaction vector -> 6D whitened z)

    # Exact Mode A and Mode B physical disproportionation directions in 6D prior-whitened space:
    # Classes: 0:DDAA, 1:DDAAA, 2:DDA, 3:DAA, 4:DA, 5:AA, 6:Free
    r_modeA = np.array([0.0, 0.0, +1.0, 0.0, -2.0, 0.0, +1.0])  # 2 DA <=> DDA + Free
    r_modeB = np.array([+1.0, 0.0, 0.0, -2.0, 0.0, +1.0, 0.0])  # 2 DAA <=> DDAA + AA
    z_A = Sp_pinv_sqrt @ r_modeA; z_A /= np.linalg.norm(z_A)
    z_B = Sp_pinv_sqrt @ r_modeB; z_B /= np.linalg.norm(z_B)

    def post_cov_whitened(B_op, Sig_op):
        L = np.linalg.cholesky(0.5 * (Sig_op + Sig_op.T))
        A = np.linalg.solve(L, B_op @ Sp_sqrt)
        return A, np.linalg.inv(np.eye(6) + A.T @ A)

    A_b, P_b = post_cov_whitened(B9_R, Sig_base)
    evals_b, V_b = np.linalg.eigh(A_b.T @ A_b)
    V_weak = V_b[:, :2]

    def eig_metrics(P_t):
        eig_tot = 0.5 * (np.linalg.slogdet(P_b)[1] - np.linalg.slogdet(P_t)[1]) / np.log(2)
        eig_wk = 0.5 * np.log2(np.linalg.det(V_weak.T @ P_b @ V_weak) / np.linalg.det(V_weak.T @ P_t @ V_weak))
        eig_A = 0.5 * np.log2(float(z_A @ P_b @ z_A) / float(z_A @ P_t @ z_A))
        eig_B = 0.5 * np.log2(float(z_B @ P_b @ z_B) / float(z_B @ P_t @ z_B))
        return {"tot": float(eig_tot), "weak2d": float(eig_wk), "modeA": float(eig_A), "modeB": float(eig_B)}

    n_acc_tr = mol["mol_n_acc"][mol_tr].astype(float)
    n_don_tr = mol["mol_n_don"][mol_tr].astype(float)
    cls_tr = mol["mol_class"][mol_tr]
    g_thz_abs = np.array([np.mean(np.abs(n_don_tr[cls_tr == j] - n_acc_tr[cls_tr == j])) for j in range(7)])
    g_thz_pop = np.array([np.mean((n_don_tr[cls_tr == j] != n_acc_tr[cls_tr == j]).astype(float)) for j in range(7)])
    nD_cls = np.array([np.mean(n_don_tr[cls_tr == j]) for j in range(7)])
    g_2don = np.array([np.mean((n_don_tr[cls_tr == j] == 2).astype(float)) for j in range(7)])
    J_cov = g_2don - (0.5 * float(p0 @ nD_cls)) * nD_cls

    eig_out = {}
    _, P_ir = post_cov_whitened(np.vstack([B9_R, B9_I]), (SIGMA ** 2) * np.eye(2 * M) + Sd4[:2 * M, :2 * M])
    eig_out["hod_ir"] = eig_metrics(P_ir)

    idx_3m = np.r_[0:M, 2 * M:4 * M]
    _, P_iso = post_cov_whitened(np.vstack([B9_R, Biso_R, Biso_I]), (SIGMA ** 2) * np.eye(3 * M) + Sd4[np.ix_(idx_3m, idx_3m)])
    eig_out["isomix_xH020"] = eig_metrics(P_iso)

    for key, g_row in [("thz_abs", g_thz_abs), ("thz_pop", g_thz_pop), ("2dir_cov", J_cov)]:
        eig_out[key] = {}
        for tau in TAU_GRID:
            B_op = np.vstack([B9_R, g_row[None, :]])
            Sig_op = np.block([[Sig_base, np.zeros((M, 1))], [np.zeros((1, M)), np.array([[tau ** 2]])]])
            _, P_t = post_cov_whitened(B_op, Sig_op)
            eig_out[key][f"tau_{tau}"] = eig_metrics(P_t)

    # 40-replicate disjoint held-out recovery across ALL 5 rows at unified TAU_MAIN = 0.015!
    f1_vec = np.array([(n_don_tr[cls_tr == j] == 1).mean() for j in range(7)])
    # Water A / Water B: the fixed 22.6% / 31.4% single-donor pair used for all shipped results
    # (near-degenerate on M_9 under Sigma_delta). It was first found as the bare-noise dchi2 = 1 pair
    # of the earlier 7-class basis. deg_pi1 / deg_pi2 in the same cache hold M_9's own bare-noise
    # pair (25.8% / 31.4%), which is not the pair reported here.
    pi_A, pi_B = pc_shipped["waterA_pi"], pc_shipped["waterB_pi"]

    N_REP = 40
    rng_t3 = np.random.default_rng(2027)
    Sig_hod_J = (SIGMA ** 2) * np.eye(2 * M) + Sd4[:2 * M, :2 * M]
    Sig_iso_3m = (SIGMA ** 2) * np.eye(3 * M) + Sd4[np.ix_(idx_3m, idx_3m)]

    rec_out = {}
    npz_arrays = {}
    for wkey, pi_target, other_true in [("WaterA", pi_A, float(f1_vec @ pi_B)), ("WaterB", pi_B, float(f1_vec @ pi_A))]:
        Y_c, pi_emp = synth_4ch_disjoint(mol_te, np.tile(pi_target, (N_REP, 1)), n_mol=12500, seed=int(rng_t3.integers(1e6)))
        f1_true = pi_emp @ f1_vec
        Y_o = Y_c + rng_t3.normal(0.0, SIGMA, size=Y_c.shape)
        y_abs = (pi_emp @ g_thz_abs) + rng_t3.normal(0.0, TAU_MAIN, size=N_REP)
        y_pop = (pi_emp @ g_thz_pop) + rng_t3.normal(0.0, TAU_MAIN, size=N_REP)
        cov_true = np.array([float(p @ g_2don - (0.5 * float(p @ nD_cls)) ** 2) for p in pi_emp])
        y_2dir = cov_true + rng_t3.normal(0.0, TAU_MAIN, size=N_REP)

        rec_out[wkey] = {"true_mean_pct": float(np.mean(f1_true) * 100)}
        # Base HOD Raman MCMC draws (used for exact importance reweighting of scalar probes!)
        ch_r, dg_r = bp.run_exact_mcmc(Y_o[:, :M], B9_R, alpha, SIGMA, Sigma=Sig_base, n_chains=8, n_burn=600, n_steps=1000, thin=4, n_workers=2, seed=42)
        s_r = ch_r.reshape(N_REP, -1, 7)

        # Row 1: HOD Raman + IR
        ch_j, dg_j = bp.run_exact_mcmc(Y_o[:, :2 * M], np.vstack([B9_R, B9_I]), alpha, SIGMA, Sigma=Sig_hod_J, n_chains=8, n_burn=600, n_steps=1000, thin=4, n_workers=2, seed=43)
        f1_j = ch_j.reshape(N_REP, -1, 7) @ f1_vec

        # Row 4: HOD Raman + x_H=0.20 IsoMix R+IR
        ch_iso, dg_iso = bp.run_exact_mcmc(Y_o[:, idx_3m], np.vstack([B9_R, Biso_R, Biso_I]), alpha, SIGMA, Sigma=Sig_iso_3m, n_chains=8, n_burn=600, n_steps=1000, thin=4, n_workers=2, seed=44)
        f1_iso = ch_iso.reshape(N_REP, -1, 7) @ f1_vec

        def score_samples(f1_draws, tag):
            q05, q50, q95 = np.percentile(f1_draws, [5, 50, 95], axis=1)
            pooled_q05, pooled_q50, pooled_q95 = np.percentile(f1_draws.ravel(), [5, 50, 95])
            cov90 = float(np.mean((f1_true >= q05) & (f1_true <= q95)))
            excl_other = float(np.mean((other_true < q05) | (other_true > q95)))
            npz_arrays[f"{wkey}_{tag}_q05"] = q05 * 100.0
            npz_arrays[f"{wkey}_{tag}_q50"] = q50 * 100.0
            npz_arrays[f"{wkey}_{tag}_q95"] = q95 * 100.0
            npz_arrays[f"{wkey}_{tag}_pooled"] = f1_draws.ravel() * 100.0
            return {
                "med_of_med_pct": float(np.median(q50) * 100),
                "med_q05_pct": float(np.median(q05) * 100),
                "med_q95_pct": float(np.median(q95) * 100),
                "med_width90_pct": float(np.median(q95 - q05) * 100),
                "pooled_q05_pct": float(pooled_q05 * 100),
                "pooled_q50_pct": float(pooled_q50 * 100),
                "pooled_q95_pct": float(pooled_q95 * 100),
                "cov90_pct": float(cov90 * 100),
                "excludes_other_truth_pct": float(excl_other * 100),
            }

        rec_out[wkey]["hod_r_ir"] = score_samples(f1_j, "hod_r_ir")
        rec_out[wkey]["isomix_xH020"] = score_samples(f1_iso, "isomix_xH020")

        # Scalar probes via exact importance resampling of base HOD Raman posterior draws s_r:
        for skey, pred_draws, y_obs in [
            ("thz_abs", s_r @ g_thz_abs, y_abs),
            ("thz_pop", s_r @ g_thz_pop, y_pop),
            ("2dir_cov", s_r @ g_2don - (0.5 * (s_r @ nD_cls)) ** 2, y_2dir),
        ]:
            logw = -0.5 * ((pred_draws - y_obs[:, None]) / TAU_MAIN) ** 2
            logw -= np.max(logw, axis=1, keepdims=True)
            w_is = np.exp(logw); w_is /= w_is.sum(axis=1, keepdims=True)
            resamp = np.zeros((N_REP, 1024))
            for i in range(N_REP):
                idx_rs = rng_t3.choice(s_r.shape[1], size=1024, replace=True, p=w_is[i])
                resamp[i] = s_r[i, idx_rs] @ f1_vec
            rec_out[wkey][skey] = score_samples(resamp, skey)

    full = {"tau_main": TAU_MAIN, "eig": eig_out, "recovery": rec_out, "runtime_sec": float(time.time() - t0)}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "eig_c1_c2_unified.json"), "w") as f:
        json.dump(full, f, indent=2)
    np.savez_compressed(os.path.join(OUT_DIR, "eig_c1_c2_unified.npz"), **npz_arrays)
    print(json.dumps(full, indent=2))


if __name__ == "__main__":
    main()
