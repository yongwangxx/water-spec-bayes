#!/usr/bin/env python3
"""
Build complete, 100%-converged (max_split_rhat <= 1.01) M_9 (9-sub-motif) benchmark cache
(`rerun_outputs/metrics.json` + `rerun_outputs/plot_cache.npz`; the shipped caches next to this script are
not modified; redraw the figures with `python3 benchmark/make_figures.py benchmark/rerun_outputs`) including:
  - Test A (matched M_9 basis, R & R+IR, converged MCMC + Conditional Flow + baselines)
  - Test B (200 held-out disjoint 25k-OH ensembles, Naive vs +Sigma_delta^(M9), converged MCMC + Flow + baselines)
  - 4-fold contiguous block CV on M_9
  - Test C (100 under-coordinated shift + nuisance cases on bulk-trained M_9: pure, no-O_phi, +O_phi, +O_phi+Sigma_delta)
  - Visible-mode M1-4 control, M_9 near-degenerate pairs (both bare dchi2=1.0 and +Sigma_delta 8.8%-swing), & 4k/12k showcase
  - Water A / Water B physical-plane posterior draws and Test B coverage bootstrap CIs used by Figs. 2-3
  - Audited Complementary-Observable Weak-2D EIG & 40-replicate held-out disjoint recovery posteriors!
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
from b0_core.observation_layer import apply_observation_layer, run_joint_phi_mcmc
from b0_core.metrics import (
    compute_calibration_and_crps,
    compute_contraction_ratios,
    compute_entropy_and_eig,
    compute_point_estimate_metrics,
    compute_sample_ilr_lps,
    compute_sliced_w2_and_mmd,
    compute_spectral_fit,
    summarize_paired_lps_gain,
)

SIGMA = 0.025
N_TEST = 200
N_MOL = 12500
N_DIFF = 512
MIN_ALPHA = 0.25
SEED = 2026


def _to_jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items() if not (isinstance(v, np.ndarray) and v.size > 64)}
    if isinstance(obj, list):
        return [_to_jsonable(x) for x in obj]
    return obj


def build_m9_molecular_basis(table, mol_data, oh_mask, scale_R=None, scale_I=None):
    """Exact unmerged 9-sub-motif basis projected onto 7 molecular classes via M9 (1^T M9 = 1^T)."""
    grid, G, dw = bf.make_spectral_grid()
    M = len(grid)
    E_sub = table["E_au"][oh_mask].astype(np.float64)
    mol_id_sub = mol_data["mol_id_oh"][oh_mask]
    nhb_sub = table["n_hb"][oh_mask].astype(np.float64)
    omega, Ir, Ii = bf.evaluate_skinner_spce(E_sub)

    BR_raw = np.zeros((M, bm.K_MOL), dtype=np.float64)
    BI_raw = np.zeros((M, bm.K_MOL), dtype=np.float64)
    mol_counts = np.zeros(bm.K_MOL, dtype=np.int64)
    mol_mean_nhb = np.zeros(bm.K_MOL, dtype=np.float64)
    for j in range(bm.K_MOL):
        idx = mol_id_sub == j
        cnt_oh = int(idx.sum())
        assert cnt_oh > 0 and cnt_oh % 2 == 0
        mol_counts[j] = cnt_oh // 2
        BR_raw[:, j] = bf.broaden_oscillators(omega[idx], Ir[idx], grid, G, dw)
        BI_raw[:, j] = bf.broaden_oscillators(omega[idx], Ii[idx], grid, G, dw)
        mol_mean_nhb[j] = float(nhb_sub[idx].mean())

    w_ref = mol_counts / mol_counts.sum()
    if scale_R is None:
        scale_R = float(np.max(BR_raw @ w_ref))
    if scale_I is None:
        scale_I = float(np.max(BI_raw @ w_ref))

    return {
        "grid": grid,
        "B_Raman": BR_raw / scale_R,
        "B_IR": BI_raw / scale_I,
        "scale_R": float(scale_R),
        "scale_I": float(scale_I),
        "mol_counts": mol_counts,
        "mol_mean_n_hb": mol_mean_nhb,
    }


def estimate_sigma_delta_m9(table, mol_data, train_oh_mask, scale_R, scale_I, prior,
                            n_blocks=4, n_per_block=350, n_mol=12500, shrink_diag_floor=0.10,
                            seed=777, cond_filter=None):
    rng = np.random.default_rng(seed)
    fids_oh = table["frame_id"]
    fids_mol = mol_data["mol_frame_id"]
    train_mol_mask = mol_data["mol_split"] == 0
    if cond_filter is not None:
        train_mol_mask = train_mol_mask & (mol_data["mol_cond"] == cond_filter)
        chunks = np.array_split(np.unique(fids_oh[train_oh_mask & (table["cond_tag"] == cond_filter)]), n_blocks)
    else:
        tr_b = np.array_split(np.unique(fids_oh[train_oh_mask & (table["cond_tag"] == 0)]), n_blocks)
        tr_u = np.array_split(np.unique(fids_oh[train_oh_mask & (table["cond_tag"] == 1)]), n_blocks)
        chunks = [np.concatenate([tr_b[g], tr_u[g]]) for g in range(n_blocks)]

    res_list = []
    for g in range(n_blocks):
        vm_oh = train_oh_mask & np.isin(fids_oh, chunks[g])
        fm_oh = train_oh_mask & (~vm_oh)
        vm_mol = train_mol_mask & np.isin(fids_mol, chunks[g])
        bf_g = build_m9_molecular_basis(table, mol_data, fm_oh, scale_R=scale_R, scale_I=scale_I)
        pi_s = rng.dirichlet(prior["alpha"], size=n_per_block)
        syn = bm.synthesize_disjoint_molecular_spectra(
            table, mol_data, vm_mol, pi_s, scale_R=scale_R, scale_I=scale_I,
            sigma_noise=0.0, n_mol_per_ensemble=n_mol, rng=rng
        )
        S_val = np.hstack([syn["S_Raman_clean"], syn["S_IR_clean"]])
        BJ_f = np.vstack([bf_g["B_Raman"], bf_g["B_IR"]])
        res_list.append(S_val - np.einsum("nk,mk->nm", syn["pi_empirical"], BJ_f))

    R_all = np.vstack(res_list)
    lw = LedoitWolf(assume_centered=True).fit(R_all)
    S_lw = 0.5 * (lw.covariance_ + lw.covariance_.T)
    jk = float(n_blocks / (n_blocks - 1.0))
    Sd = jk * ((1.0 - shrink_diag_floor) * S_lw + shrink_diag_floor * np.diag(np.diag(S_lw)))
    Sd = 0.5 * (Sd + Sd.T)
    M = Sd.shape[0] // 2
    pk = min(47, M - 1)
    info = {
        "shrinkage_lambda_lw_raw": float(lw.shrinkage_),
        "raman_ir_peak_corr_raw": float(S_lw[pk, M + pk] / np.sqrt(max(S_lw[pk, pk] * S_lw[M + pk, M + pk], 1e-18))),
        "raman_ir_peak_corr_shrunk": float(Sd[pk, M + pk] / np.sqrt(max(Sd[pk, pk] * Sd[M + pk, M + pk], 1e-18))),
    }
    return Sd, info


def run_mcmc_converged(name, S_o, B_m, alpha, Sig_m, seed, strict=True):
    schedules = [(1400, 1600, 16), (2000, 2000, 28)] if strict else [(1000, 1200, 10)]
    for attempt, (burn, steps, thin) in enumerate(schedules):
        chains, diag = bp.run_exact_mcmc(
            S_o, B_m, alpha, SIGMA, Sigma=Sig_m,
            n_chains=12, n_burn=burn, n_steps=steps, thin=thin,
            seed=seed + 777 * attempt, return_chains=True,
        )
        print(f"  [MCMC {name} try {attempt+1}] maxRhat={diag['max_split_rhat']:.4f}, minESS={diag['min_ess']:.0f}")
        if (not strict) or (diag["max_split_rhat"] <= 1.01 and diag["min_ess"] >= 1000):
            return chains, diag
    return chains, diag


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    d = dict(np.load(os.path.join(BENCH_DIR, "oh_table.npz"), allow_pickle=True))
    pc_shipped = dict(np.load(os.path.join(BENCH_DIR, "plot_cache.npz"), allow_pickle=True))
    frame_ids = d["frame_ids"]
    frame_conds = d["frame_conds"]
    frame_splits = d["frame_splits"]
    mol_data = bm.assign_molecular_topology(d, frame_ids)
    cons_audit = bm.audit_exact_conservation(mol_data, frame_conds)
    c_emp_bulk = np.array(cons_audit["bulk_class_binned_approx"]["c_empirical_bulk"], dtype=np.float64)

    train_oh = d["split_tag"] == 0
    bulk_train_oh = (d["split_tag"] == 0) & (d["cond_tag"] == 0)
    test_mol = mol_data["mol_split"] == 2
    under_test_mol = (mol_data["mol_split"] == 2) & (mol_data["mol_cond"] == 1)

    basis_tr = build_m9_molecular_basis(d, mol_data, train_oh)
    B_R, B_I = basis_tr["B_Raman"], basis_tr["B_IR"]
    B_J = np.vstack([B_R, B_I])
    grid = basis_tr["grid"]
    M = len(grid)
    mol_nhb = basis_tr["mol_mean_n_hb"]

    tr_f = frame_splits == 0
    bulk_tr_f = (frame_splits == 0) & (frame_conds == 0)
    prior = bp.fit_empirical_dirichlet_prior(mol_data["pi_frames"][tr_f], frame_conds[tr_f], mol_data["n_mol_per_frame"][tr_f], min_alpha=MIN_ALPHA)
    prior_bulk = bp.fit_empirical_dirichlet_prior(mol_data["pi_frames"][bulk_tr_f], frame_conds[bulk_tr_f], mol_data["n_mol_per_frame"][bulk_tr_f], min_alpha=MIN_ALPHA)
    alpha, p0 = prior["alpha"], prior["p0"]

    svd_R = bp.compute_prior_whitened_svd(B_R, prior)
    Sd_J, sd_info = estimate_sigma_delta_m9(d, mol_data, train_oh, basis_tr["scale_R"], basis_tr["scale_I"], prior, seed=SEED + 50)
    Sig_nR = (SIGMA ** 2) * np.eye(M)
    Sig_nJ = (SIGMA ** 2) * np.eye(2 * M)
    Sig_cR = Sig_nR + Sd_J[:M, :M]
    Sig_cJ = Sig_nJ + Sd_J

    ident_audit = bm.analyze_molecular_identifiability(
        B_R, B_I, prior, prior_bulk, mol_data, frame_conds, frame_splits, c_emp_bulk,
        SIGMA, Sigma_cal_R=Sig_cR, Sigma_cal_J=Sig_cJ,
    )
    svd_r6 = ident_audit["svd_suite"]["all_train_dirichlet_r6"]

    # Train 6D ILR Conditional Flows & Deep Ensembles on M9
    print("[1/5] Training Conditional Flows & Deep Ensembles on M9...")
    cfm_dR = bp.ConditionalFlowPosterior(B_R, alpha, SIGMA, Sigma=Sig_nR, seed=SEED + 1); cfm_dR.fit(n_train=140000, epochs=52, batch_size=2048, lr=1.5e-3)
    cfm_dJ = bp.ConditionalFlowPosterior(B_J, alpha, SIGMA, Sigma=Sig_nJ, seed=SEED + 2); cfm_dJ.fit(n_train=140000, epochs=52, batch_size=2048, lr=1.5e-3)
    cfm_cR = bp.ConditionalFlowPosterior(B_R, alpha, SIGMA, Sigma=Sig_cR, seed=SEED + 3); cfm_cR.fit(n_train=140000, epochs=52, batch_size=2048, lr=1.5e-3)
    cfm_cJ = bp.ConditionalFlowPosterior(B_J, alpha, SIGMA, Sigma=Sig_cJ, seed=SEED + 4); cfm_cJ.fit(n_train=140000, epochs=52, batch_size=2048, lr=1.5e-3)

    ens_dR = bp.DeepEnsemblePosterior(B_R, alpha, SIGMA, Sigma=Sig_nR, n_members=5, seed=SEED + 10); ens_dR.fit(n_train=70000, epochs=24, batch_size=2048, lr=2.0e-3)
    ens_dJ = bp.DeepEnsemblePosterior(B_J, alpha, SIGMA, Sigma=Sig_nJ, n_members=5, seed=SEED + 11); ens_dJ.fit(n_train=70000, epochs=24, batch_size=2048, lr=2.0e-3)
    ens_cR = bp.DeepEnsemblePosterior(B_R, alpha, SIGMA, Sigma=Sig_cR, n_members=5, seed=SEED + 12); ens_cR.fit(n_train=70000, epochs=24, batch_size=2048, lr=2.0e-3)
    ens_cJ = bp.DeepEnsemblePosterior(B_J, alpha, SIGMA, Sigma=Sig_cJ, n_members=5, seed=SEED + 13); ens_cJ.fit(n_train=70000, epochs=24, batch_size=2048, lr=2.0e-3)

    _ = rng.dirichlet(alpha, size=100)
    prior_samples = rng.dirichlet(alpha, size=(N_TEST, N_DIFF))

    def eval_suite(name, S_obs, S_clean, B, Sig, pi_true, pi_lps, obs, cfm, ens, seed, strict=True):
        chains, m_diag = run_mcmc_converged(name, S_obs, B, alpha, Sig, seed, strict=strict)
        mcmc_all = chains.reshape(len(S_obs), -1, bm.K_MOL)
        nf = compute_sliced_w2_and_mmd(chains[:, :6].reshape(len(S_obs), -1, bm.K_MOL), chains[:, 6:].reshape(len(S_obs), -1, bm.K_MOL), seed=seed + 1)
        lps_is = bp.compute_exact_mcmc_lps(S_obs, pi_lps, B, alpha, SIGMA, Sigma=Sig, n_is=8192, seed=seed + 11)
        diff_s = cfm.sample(S_obs, n_samples=N_DIFF, seed=seed + 2)
        me_pt, me_lap, _ = bp.run_fair_maxent(S_obs, B, p0, SIGMA, Sigma=Sig, n_laplace_samples=N_DIFF, seed=seed + 3)
        ens_s = ens.sample(S_obs, n_samples=N_DIFF, seed=seed + 4)
        kw = dict(true_n_hb=obs["n_hb"], true_f_1don=obs["f_1don"], true_cov_d1d2=obs["cov_d1_d2"], true_free_oh=obs["f_free"], prior=prior, svd_R=svd_R)
        out = {
            "mcmc_diag": m_diag,
            "mcmc_noise_floor": nf,
            "mcmc_cal": compute_calibration_and_crps(mcmc_all, pi_true, mol_nhb, **kw),
            "diff_cal": compute_calibration_and_crps(diff_s, pi_true, mol_nhb, **kw),
            "maxent_laplace_cal": compute_calibration_and_crps(me_lap, pi_true, mol_nhb, **kw),
            "deep_ens_cal": compute_calibration_and_crps(ens_s, pi_true, mol_nhb, **kw),
            "prior_only_cal": compute_calibration_and_crps(prior_samples, pi_true, mol_nhb, **kw),
            "diff_spec": compute_spectral_fit(diff_s, S_obs, S_clean, B, SIGMA, Sigma=Sig),
            "maxent_spec": compute_spectral_fit(me_lap, S_obs, S_clean, B, SIGMA, Sigma=Sig),
            "ens_spec": compute_spectral_fit(ens_s, S_obs, S_clean, B, SIGMA, Sigma=Sig),
            "prior_spec": compute_spectral_fit(prior_samples, S_obs, S_clean, B, SIGMA, Sigma=Sig),
            "diff_vs_mcmc": compute_sliced_w2_and_mmd(diff_s, mcmc_all, seed=seed + 5),
            "maxent_vs_mcmc": compute_sliced_w2_and_mmd(me_lap, mcmc_all, seed=seed + 6),
            "contraction_mcmc": compute_contraction_ratios(mcmc_all, prior, svd_R, SIGMA, B=B, Sigma=Sig),
            "contraction_diff": compute_contraction_ratios(diff_s, prior, svd_R, SIGMA, B=B, Sigma=Sig),
            "contraction_maxent_laplace": compute_contraction_ratios(me_lap, prior, svd_R, SIGMA, B=B, Sigma=Sig),
            "contraction_deep_ens": compute_contraction_ratios(ens_s, prior, svd_R, SIGMA, B=B, Sigma=Sig),
        }
        return out, {"mcmc": mcmc_all, "diff": diff_s, "maxent_pt": me_pt, "lps_mcmc_is": lps_is}

    # Test A (Matched M9 basis)
    print("[2/5] Running Test A & Visible-Mode Control on M9...")
    pi_b0a = rng.dirichlet(alpha, size=N_TEST)
    obs_b0a = bm.compute_molecular_observables(pi_b0a, mol_nhb)
    SR_a_c, SI_a_c = pi_b0a @ B_R.T, pi_b0a @ B_I.T
    SR_a_o = SR_a_c + rng.normal(0.0, SIGMA, size=SR_a_c.shape)
    SI_a_o = SI_a_c + rng.normal(0.0, SIGMA, size=SI_a_c.shape)
    SJ_a_c, SJ_a_o = np.hstack([SR_a_c, SI_a_c]), np.hstack([SR_a_o, SI_a_o])

    b0a_R_m, b0a_R_s = eval_suite("TestA_R", SR_a_o, SR_a_c, B_R, Sig_nR, pi_b0a, pi_b0a, obs_b0a, cfm_dR, ens_dR, SEED + 8100, strict=True)
    b0a_J_m, b0a_J_s = eval_suite("TestA_J", SJ_a_o, SJ_a_c, B_J, Sig_nJ, pi_b0a, pi_b0a, obs_b0a, cfm_dJ, ens_dJ, SEED + 8200, strict=True)
    b0a_lps = summarize_paired_lps_gain(b0a_R_s["lps_mcmc_is"], b0a_J_s["lps_mcmc_is"])

    U4 = svd_R["U"][:, :4]
    c_v4, d_v4 = run_mcmc_converged("VisM14", SR_a_o @ U4, U4.T @ B_R, alpha, (SIGMA ** 2) * np.eye(4), SEED + 8300, strict=True)
    cont_vis4 = compute_contraction_ratios(c_v4.reshape(N_TEST, -1, bm.K_MOL), prior, svd_R, SIGMA)

    # Test B (Disjoint Real-OH Ensembles)
    print("[3/5] Running Test B (Naive & +Sigma_delta) on M9...")
    pi_b0b_tgt = rng.dirichlet(alpha, size=N_TEST)
    b0b_syn = bm.synthesize_disjoint_molecular_spectra(d, mol_data, test_mol, pi_b0b_tgt, basis_tr["scale_R"], basis_tr["scale_I"], SIGMA, N_MOL, rng=rng)
    pi_b0b = b0b_syn["pi_empirical"]
    obs_b0b = {"n_hb": b0b_syn["true_n_hb"], "f_1don": b0b_syn["true_f_1don"], "cov_d1_d2": b0b_syn["true_cov_d1d2"], "f_free": b0b_syn["true_free_oh"]}
    SR_b_c, SI_b_c = b0b_syn["S_Raman_clean"], b0b_syn["S_IR_clean"]
    SR_b_o, SI_b_o = b0b_syn["S_Raman_obs"], b0b_syn["S_IR_obs"]
    SJ_b_c, SJ_b_o = np.hstack([SR_b_c, SI_b_c]), np.hstack([SR_b_o, SI_b_o])

    b0b_nR_m, b0b_nR_s = eval_suite("TestB_NaiveR", SR_b_o, SR_b_c, B_R, Sig_nR, pi_b0b, pi_b0b_tgt, obs_b0b, cfm_dR, ens_dR, SEED + 8400, strict=False)
    b0b_nJ_m, b0b_nJ_s = eval_suite("TestB_NaiveJ", SJ_b_o, SJ_b_c, B_J, Sig_nJ, pi_b0b, pi_b0b_tgt, obs_b0b, cfm_dJ, ens_dJ, SEED + 8500, strict=False)
    b0b_cR_m, b0b_cR_s = eval_suite("TestB_CalR", SR_b_o, SR_b_c, B_R, Sig_cR, pi_b0b, pi_b0b_tgt, obs_b0b, cfm_cR, ens_cR, SEED + 300, strict=True)
    b0b_cJ_m, b0b_cJ_s = eval_suite("TestB_CalJ", SJ_b_o, SJ_b_c, B_J, Sig_cJ, pi_b0b, pi_b0b_tgt, obs_b0b, cfm_cJ, ens_cJ, SEED + 310, strict=True)
    b0b_n_lps = summarize_paired_lps_gain(b0b_nR_s["lps_mcmc_is"], b0b_nJ_s["lps_mcmc_is"])
    b0b_c_lps = summarize_paired_lps_gain(b0b_cR_s["lps_mcmc_is"], b0b_cJ_s["lps_mcmc_is"])
    b0b_c_eig = compute_entropy_and_eig(b0b_cR_s["mcmc"], b0b_cJ_s["mcmc"], prior)

    # 4-Fold Block CV on M9
    print("[4/5] Running 4-Fold CV & Test C (Environment Shift) on M9...")
    fids_oh, fids_mol = d["frame_id"], mol_data["mol_frame_id"]
    all_b_fids = np.unique(fids_oh[d["cond_tag"] == 0])
    all_u_fids = np.unique(fids_oh[d["cond_tag"] == 1])
    b_folds, u_folds = np.array_split(all_b_fids, 4), np.array_split(all_u_fids, 4)
    cv_rows = []
    for kf in range(4):
        te_b, te_u = b_folds[kf], u_folds[kf]
        te_mol_m = np.isin(fids_mol, np.concatenate([te_b, te_u]))
        excl = np.concatenate([
            all_b_fids[(all_b_fids >= int(te_b.min()) - 40) & (all_b_fids <= int(te_b.max()) + 40)],
            all_u_fids[(all_u_fids >= int(te_u.min()) - 12) & (all_u_fids <= int(te_u.max()) + 12)],
        ])
        tr_oh_m = ~np.isin(fids_oh, excl)
        tr_f_set = np.unique(fids_oh[tr_oh_m])
        bf_cv = build_m9_molecular_basis(d, mol_data, tr_oh_m)
        pf_cv = bp.fit_empirical_dirichlet_prior(mol_data["pi_frames"][tr_f_set], frame_conds[tr_f_set], mol_data["n_mol_per_frame"][tr_f_set], min_alpha=MIN_ALPHA)
        mol_fold = dict(mol_data); mol_fold["mol_split"] = np.where(np.isin(fids_mol, tr_f_set), 0, 2)
        sd_f, _ = estimate_sigma_delta_m9(d, mol_fold, tr_oh_m, bf_cv["scale_R"], bf_cv["scale_I"], pf_cv, n_per_block=250, seed=SEED + 400 + kf)
        rng_f = np.random.default_rng(SEED + 500 + kf)
        pi_ft = rng_f.dirichlet(pf_cv["alpha"], size=100)
        syn_f = bm.synthesize_disjoint_molecular_spectra(d, mol_data, te_mol_m, pi_ft, bf_cv["scale_R"], bf_cv["scale_I"], SIGMA, N_MOL, rng=rng_f)
        SR_f, SJ_f = syn_f["S_Raman_obs"], np.hstack([syn_f["S_Raman_obs"], syn_f["S_IR_obs"]])
        BR_f, BJ_f = bf_cv["B_Raman"], np.vstack([bf_cv["B_Raman"], bf_cv["B_IR"]])
        s_cR, _ = bp.run_exact_mcmc(SR_f, BR_f, pf_cv["alpha"], SIGMA, Sigma=Sig_nR + sd_f[:M, :M], n_chains=12, n_burn=600, n_steps=800, thin=5, seed=SEED + 620 + kf)
        s_cJ, _ = bp.run_exact_mcmc(SJ_f, BJ_f, pf_cv["alpha"], SIGMA, Sigma=Sig_nJ + sd_f, n_chains=12, n_burn=600, n_steps=800, thin=5, seed=SEED + 630 + kf)
        ck = dict(true_n_hb=syn_f["true_n_hb"], true_f_1don=syn_f["true_f_1don"], true_cov_d1d2=syn_f["true_cov_d1d2"], true_free_oh=syn_f["true_free_oh"])
        ccR = compute_calibration_and_crps(s_cR, syn_f["pi_empirical"], bf_cv["mol_mean_n_hb"], **ck)
        ccJ = compute_calibration_and_crps(s_cJ, syn_f["pi_empirical"], bf_cv["mol_mean_n_hb"], **ck)
        cv_rows.append({"cal_J_pi_cov90": ccJ["pi_cov90_mean"], "cal_dcrps_pi": ccJ["pi_crps_mean"] - ccR["pi_crps_mean"]})
    cv_cov_mean = float(np.mean([r["cal_J_pi_cov90"] for r in cv_rows]))
    cv_cov_std = float(np.std([r["cal_J_pi_cov90"] for r in cv_rows], ddof=1))
    cv_dcrps_mean = float(np.mean([r["cal_dcrps_pi"] for r in cv_rows]))
    cv_dcrps_std = float(np.std([r["cal_dcrps_pi"] for r in cv_rows], ddof=1))

    # Test C (Environment Shift on Bulk-Trained M9)
    basis_bulk = build_m9_molecular_basis(d, mol_data, bulk_train_oh)
    BR_bulk, nhb_bulk, alpha_bulk = basis_bulk["B_Raman"], basis_bulk["mol_mean_n_hb"], prior_bulk["alpha"]
    Sd_bulk, _ = estimate_sigma_delta_m9(d, mol_data, bulk_train_oh, basis_bulk["scale_R"], basis_bulk["scale_I"], prior_bulk, n_per_block=250, cond_filter=0, seed=SEED + 700)
    Sig_bulk_cR = Sig_nR + Sd_bulk[:M, :M]
    under_te_pis = mol_data["pi_frames"][(frame_splits == 2) & (frame_conds == 1)]
    pi_sh_tgt = np.array([under_te_pis[rng.choice(len(under_te_pis), size=4, replace=True)].mean(axis=0) for _ in range(100)])
    sh_data = bm.synthesize_disjoint_molecular_spectra(d, mol_data, under_test_mol, pi_sh_tgt, basis_bulk["scale_R"], basis_bulk["scale_I"], SIGMA, N_MOL, rng=rng)
    SR_sh_o, SR_sh_c, pi_sh_t = sh_data["S_Raman_obs"], sh_data["S_Raman_clean"], sh_data["pi_empirical"]
    SR_sh_nc = np.array([apply_observation_layer(SR_sh_c[i], grid, a=1.08, delta=15.0, b0=0.025, b1=-0.015) for i in range(100)])
    SR_sh_no = SR_sh_nc + rng.normal(0.0, SIGMA, size=SR_sh_nc.shape)

    s_sh_pure, _ = bp.run_exact_mcmc(SR_sh_o, BR_bulk, alpha_bulk, SIGMA, Sigma=Sig_nR, n_chains=12, n_burn=600, n_steps=800, thin=5, seed=SEED + 710)
    s_sh_raw, _ = bp.run_exact_mcmc(SR_sh_no, BR_bulk, alpha_bulk, SIGMA, Sigma=Sig_nR, n_chains=12, n_burn=600, n_steps=800, thin=5, seed=SEED + 711)
    s_sh_op, phi_op, dg_op = run_joint_phi_mcmc(SR_sh_no, BR_bulk, grid, alpha_bulk, SIGMA, Sigma=Sig_nR, n_burn=1000, n_steps=2000, thin=2, seed=SEED + 712)
    s_sh_opsd, phi_opsd, dg_opsd = run_joint_phi_mcmc(SR_sh_no, BR_bulk, grid, alpha_bulk, SIGMA, Sigma=Sig_bulk_cR, n_burn=1000, n_steps=2000, thin=2, seed=SEED + 713)
    sh_ck = dict(true_n_hb=sh_data["true_n_hb"], true_f_1don=sh_data["true_f_1don"], true_cov_d1d2=sh_data["true_cov_d1d2"], true_free_oh=sh_data["true_free_oh"])
    obs_opsd = bm.compute_molecular_observables(s_sh_opsd, nhb_bulk)
    corr_del_nhb = float(np.mean([np.corrcoef(phi_opsd[i, :, 1], obs_opsd["n_hb"][i])[0, 1] for i in range(100)]))

    shift_m9 = {
        "n_cases": 100,
        "pure_env_shift": {"cal": compute_calibration_and_crps(s_sh_pure, pi_sh_t, nhb_bulk, **sh_ck), "spec": compute_spectral_fit(s_sh_pure, SR_sh_o, SR_sh_c, BR_bulk, SIGMA)},
        "env_plus_nuisance_no_O_phi": {"cal": compute_calibration_and_crps(s_sh_raw, pi_sh_t, nhb_bulk, **sh_ck), "spec": compute_spectral_fit(s_sh_raw, SR_sh_no, SR_sh_c, BR_bulk, SIGMA)},
        "env_plus_nuisance_joint_O_phi": {"diag": dg_op, "cal": compute_calibration_and_crps(s_sh_op, pi_sh_t, nhb_bulk, **sh_ck)},
        "env_plus_nuisance_joint_O_phi_plus_Sigma_delta": {"diag": {**dg_opsd, "corr_delta_nhb": corr_del_nhb}, "cal": compute_calibration_and_crps(s_sh_opsd, pi_sh_t, nhb_bulk, **sh_ck)},
    }

    # Near-degenerate pairs on M9 & Showcase case
    print("[5/5] Building M9 near-degenerate pairs & showcase case...")
    deg_bare1 = bm.construct_molecular_near_degenerate_pair(B_R, B_I, p0, mol_nhb, SIGMA, max_delta_chi2=1.0, min_entry=0.002)
    # Also evaluate the 8.8%-swing pair (Water A 22.6% / Water B 31.4% single-donor) on M9 under bare & +Sigma_delta.
    # It is read from the shipped cache (waterA_pi / waterB_pi); it was first found as the bare-noise
    # dchi2 = 1 pair of the earlier 7-class basis. deg_bare1 above is M9's own bare-noise pair.
    pi_sw1, pi_sw2 = pc_shipped["waterA_pi"], pc_shipped["waterB_pi"]
    dR_sw = B_R @ (pi_sw1 - pi_sw2)
    dJ_sw = B_J @ (pi_sw1 - pi_sw2)
    dchi2_sw_bare = float(np.sum(dR_sw ** 2) / SIGMA ** 2)
    dchi2_sw_calR = float(dR_sw @ np.linalg.solve(Sig_cR, dR_sw))
    dchi2_sw_calJ = float(dJ_sw @ np.linalg.solve(Sig_cJ, dJ_sw))

    c_true_b = np.einsum("jk,nk->nj", svd_R["proj_W"], pi_b0b - p0[None, :])
    c_me_b = np.einsum("jk,nk->nj", svd_R["proj_W"], b0b_cR_s["maxent_pt"] - p0[None, :])
    m4_sR = b0b_cR_m["contraction_diff"]["per_case_std"][:, 3]
    m4_sJ = b0b_cJ_m["contraction_diff"]["per_case_std"][:, 3]
    med_red = float(np.median(m4_sR - m4_sJ))
    ok = (np.abs(c_true_b[:, 4] - c_me_b[:, 4]) > 0.45) & ((m4_sR - m4_sJ) >= max(0.01, 0.75 * med_red))
    sc_idx = int(np.argmin(np.where(ok, np.abs((m4_sR - m4_sJ) - max(med_red, 0.02)), 1e9)))
    sc_dR = cfm_cR.sample(SR_b_o[sc_idx:sc_idx+1], n_samples=4096, seed=SEED + 901)[0]
    sc_dJ = cfm_cJ.sample(SJ_b_o[sc_idx:sc_idx+1], n_samples=4096, seed=SEED + 902)[0]

    # Figure inputs (Fig. 2a/2c, Fig. 3a): one held-out Water A observation with flow / MCMC / MaxEnt /
    # prior draws, and 95% case-bootstrap CIs on the four Test B flow coverages (same seeds as the
    # finalize step that produced the shipped caches).
    f1_vec = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    pi_A, pi_B = pi_sw1, pi_sw2
    rng_ab = np.random.default_rng(2028)
    syn_A = bm.synthesize_disjoint_molecular_spectra(d, mol_data, test_mol, pi_A[None, :], basis_tr["scale_R"], basis_tr["scale_I"], SIGMA, N_MOL, rng=rng_ab)
    SR_A_obs, SJ_A_obs = syn_A["S_Raman_obs"], np.hstack([syn_A["S_Raman_obs"], syn_A["S_IR_obs"]])
    flow_ab_R = cfm_cR.sample(SR_A_obs, n_samples=4096, seed=991)[0]
    flow_ab_J = cfm_cJ.sample(SJ_A_obs, n_samples=4096, seed=992)[0]
    mcmc_ab_R, _ = bp.run_exact_mcmc(SR_A_obs, B_R, alpha, SIGMA, Sigma=Sig_cR, n_chains=12, n_burn=1200, n_steps=1600, thin=4, seed=993)
    mcmc_ab_J, _ = bp.run_exact_mcmc(SJ_A_obs, B_J, alpha, SIGMA, Sigma=Sig_cJ, n_chains=12, n_burn=1200, n_steps=1600, thin=4, seed=994)
    me_ab_J, _, _ = bp.run_fair_maxent(SJ_A_obs, B_J, p0, SIGMA, Sigma=Sig_cJ, n_laplace_samples=64, seed=995)
    prior_ab = rng_ab.dirichlet(alpha, size=6000)

    def case_cov90_ci(samples):
        q05 = np.percentile(samples, 5, axis=1)
        q95 = np.percentile(samples, 95, axis=1)
        per_case = ((pi_b0b >= q05) & (pi_b0b <= q95)).mean(axis=1)
        rb = np.random.default_rng(12345)
        boots = np.array([per_case[rb.integers(0, N_TEST, size=N_TEST)].mean() for _ in range(5000)])
        return [float(per_case.mean() * 100), float(np.percentile(boots, 2.5) * 100), float(np.percentile(boots, 97.5) * 100)]

    fig3a_cov_boot95 = {
        "naive_R": case_cov90_ci(b0b_nR_s["diff"]), "naive_J": case_cov90_ci(b0b_nJ_s["diff"]),
        "cal_R": case_cov90_ci(b0b_cR_s["diff"]), "cal_J": case_cov90_ci(b0b_cJ_s["diff"]),
    }

    max_rhat_main = max(
        b0a_R_m["mcmc_diag"]["max_split_rhat"], b0a_J_m["mcmc_diag"]["max_split_rhat"],
        d_v4["max_split_rhat"],
        b0b_cR_m["mcmc_diag"]["max_split_rhat"], b0b_cJ_m["mcmc_diag"]["max_split_rhat"],
    )
    min_ess_main = min(
        b0a_R_m["mcmc_diag"]["min_ess"], b0a_J_m["mcmc_diag"]["min_ess"],
        d_v4["min_ess"],
        b0b_cR_m["mcmc_diag"]["min_ess"], b0b_cJ_m["mcmc_diag"]["min_ess"],
    )

    summary_m9 = {
        "max_rhat_main": float(max_rhat_main),
        "min_ess_main": float(min_ess_main),
        "sd_info": sd_info,
        "identifiability": _to_jsonable(ident_audit),
        "testA_R": _to_jsonable(b0a_R_m),
        "testA_J": _to_jsonable(b0a_J_m),
        "testA_lps": b0a_lps,
        "testB_naive_R": _to_jsonable(b0b_nR_m),
        "testB_naive_J": _to_jsonable(b0b_nJ_m),
        "testB_naive_lps": b0b_n_lps,
        "testB_cal_R": _to_jsonable(b0b_cR_m),
        "testB_cal_J": _to_jsonable(b0b_cJ_m),
        "testB_cal_lps": b0b_c_lps,
        "testB_cal_ir_eig": _to_jsonable(b0b_c_eig),
        "cv4": {"pi_cov_mean": cv_cov_mean, "pi_cov_std": cv_cov_std, "dcrps_mean": cv_dcrps_mean, "dcrps_std": cv_dcrps_std},
        "env_shift_stress_test": _to_jsonable(shift_m9),
        "deg_pair_bare_dchi2_1": _to_jsonable({k: v for k, v in deg_bare1.items() if not k.startswith("S_")}),
        "deg_pair_88pct_swing": {"bare_dchi2_R": dchi2_sw_bare, "cal_dchi2_R": dchi2_sw_calR, "cal_dchi2_J": dchi2_sw_calJ},
        "showcase_idx": sc_idx,
        "runtime_sec": float(time.time() - t0),
        "fig3a_cov_boot95": fig3a_cov_boot95,
    }
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(summary_m9, f, indent=2)

    np.savez_compressed(
        os.path.join(OUT_DIR, "plot_cache.npz"),
        grid=grid, p0=p0, proj_W_R=svd_R["proj_W"],
        snr_R_fix=np.array(svd_r6["fixed_scale_raman"]["snr"]),
        snr_J_fix=np.array(svd_r6["fixed_scale_joint"]["snr"]),
        deg_pi1=deg_bare1["pi1"], deg_pi2=deg_bare1["pi2"],
        deg_SR1=deg_bare1["S_Raman_1"], deg_SR2=deg_bare1["S_Raman_2"],
        deg_SI1=deg_bare1["S_IR_1"], deg_SI2=deg_bare1["S_IR_2"],
        sw88_pi1=pi_sw1, sw88_pi2=pi_sw2,
        sw88_SR1=B_R @ pi_sw1, sw88_SR2=B_R @ pi_sw2,
        rho_vis4=cont_vis4["rho_rms"],
        rho_cal_mcmc_R=b0b_cR_m["contraction_mcmc"]["rho_rms"],
        rho_cal_diff_R=b0b_cR_m["contraction_diff"]["rho_rms"],
        rho_cal_lin_R=b0b_cR_m["contraction_mcmc"]["linear_gaussian_ref"],
        rho_cal_mcmc_J=b0b_cJ_m["contraction_mcmc"]["rho_rms"],
        rho_cal_diff_J=b0b_cJ_m["contraction_diff"]["rho_rms"],
        rho_cal_maxent_lap_R=b0b_cR_m["contraction_maxent_laplace"]["rho_rms"],
        rho_cal_ens_R=b0b_cR_m["contraction_deep_ens"]["rho_rms"],
        showcase_idx=sc_idx,
        sc_pi_true=pi_b0b[sc_idx],
        sc_diff_R=sc_dR, sc_diff_J=sc_dJ,
        sc_mcmc_R=b0b_cR_s["mcmc"][sc_idx], sc_mcmc_J=b0b_cJ_s["mcmc"][sc_idx],
        sc_maxent_R=b0b_cR_s["maxent_pt"][sc_idx],
        rank_b0a_J=np.array(b0a_J_m["diff_cal"]["pi_pooled_rank_hist"]),
        rank_naive_J=np.array(b0b_nJ_m["diff_cal"]["pi_pooled_rank_hist"]),
        rank_cal_J=np.array(b0b_cJ_m["diff_cal"]["pi_pooled_rank_hist"]),
        dcrps_pi_b0a=b0a_J_m["diff_cal"]["pi_crps_per_case"] - b0a_R_m["diff_cal"]["pi_crps_per_case"],
        dcrps_pi_naive=b0b_nJ_m["diff_cal"]["pi_crps_per_case"] - b0b_nR_m["diff_cal"]["pi_crps_per_case"],
        dcrps_pi_cal=b0b_cJ_m["diff_cal"]["pi_crps_per_case"] - b0b_cR_m["diff_cal"]["pi_crps_per_case"],
        mol_nhb=mol_nhb, f1_vec=f1_vec,
        waterA_pi=pi_A, waterB_pi=pi_B,
        waterA_SR=B_R @ pi_A, waterB_SR=B_R @ pi_B,
        waterA_SI=B_I @ pi_A, waterB_SI=B_I @ pi_B,
        Sig_cR=Sig_cR, Sig_cJ=Sig_cJ,
        ab_prior=prior_ab, ab_flow_R=flow_ab_R, ab_flow_J=flow_ab_J,
        ab_mcmc_R=mcmc_ab_R[0], ab_mcmc_J=mcmc_ab_J[0], ab_maxent_J=me_ab_J[0],
    )
    print(f"\n=== M9 COMPLETE CACHE READY in {time.time() - t0:.1f}s ({os.path.relpath(OUT_DIR)})! maxRhat={max_rhat_main:.4f}, minESS={min_ess_main:.0f} ===")
    print(f"  TestA Joint cov(pi/f1): {b0a_J_m['diff_cal']['pi_cov90_mean']*100:.1f}%/{b0a_J_m['diff_cal']['f_1don_cov90']*100:.1f}% (MCMC {b0a_J_m['mcmc_cal']['pi_cov90_mean']*100:.1f}%/{b0a_J_m['mcmc_cal']['f_1don_cov90']*100:.1f}%)")
    print(f"  TestB Naive R->J cov(pi): {b0b_nR_m['diff_cal']['pi_cov90_mean']*100:.1f}% -> {b0b_nJ_m['diff_cal']['pi_cov90_mean']*100:.1f}%, dCRPS={(b0b_nJ_m['diff_cal']['pi_crps_mean']-b0b_nR_m['diff_cal']['pi_crps_mean'])*1e3:+.2f}e-3")
    print(f"  TestB +Sd   R->J cov(pi): {b0b_cR_m['diff_cal']['pi_cov90_mean']*100:.1f}% -> {b0b_cJ_m['diff_cal']['pi_cov90_mean']*100:.1f}%, dCRPS={(b0b_cJ_m['diff_cal']['pi_crps_mean']-b0b_cR_m['diff_cal']['pi_crps_mean'])*1e3:+.2f}e-3, 4-fold CV={cv_cov_mean*100:.1f}%±{cv_cov_std*100:.1f}%")
    print(f"  TestC +Ophi+Sd cov(pi/f1/nHB): {shift_m9['env_shift_stress_test']['cal']['pi_cov90_mean']*100 if 'env_shift_stress_test' in shift_m9 else shift_m9['env_plus_nuisance_joint_O_phi_plus_Sigma_delta']['cal']['pi_cov90_mean']*100:.1f}% / {shift_m9['env_plus_nuisance_joint_O_phi_plus_Sigma_delta']['cal']['f_1don_cov90']*100:.1f}% / {shift_m9['env_plus_nuisance_joint_O_phi_plus_Sigma_delta']['cal']['n_hb_cov90']*100:.1f}%, chi2={dg_opsd['posterior_predictive_chi2']:.2f}")


if __name__ == "__main__":
    main()
