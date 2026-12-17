# `water-spec-bayes`: Generative Bayesian Inversion & Identifiability Benchmarks for Water Vibrational Spectra

Open-source benchmark code, precomputed synthetic archives, converged MCMC / conditional flow-matching results, and figure-reproduction scripts for **two-layer generative Bayesian inversion of O–H stretching Raman and IR spectra in liquid water**.

## Overview

Inverting one-dimensional (1D) O–H stretching spectra (`3000–3800 cm⁻¹`) into three-dimensional (3D) hydrogen-bond ensembles is fundamentally ill-posed: whole-molecule disproportionation exchanges (`2 DA ⇌ DDA + Free` and `2 DAA ⇌ DDAA + AA`) preserve one-body donating and free O–H bond counts while shifting single-donor molecule fractions (`f_{1-don}`) and intramolecular two-arm donation correlations (`Cov(d_1, d_2)`).

This repository provides reproducible synthetic closed-loop benchmarks across two coupled layers:
1. **Layer 1 (`benchmark/`) — Whole-Molecule 9-Sub-Motif Ensemble Posterior & Discrepancy Calibration**:
   - Exact 9-sub-motif parent-tagged vibrational operator (`B_mol = B_sub @ M_9`, `1^T M_9 = 1^T`) built from 3,103 pure-water configurations (`488,192` O–H bonds; 70% contiguous train / 5% buffer / 25% held-out test).
   - Shrinkage-regularized structured discrepancy covariance `Sigma_delta` + interpretable instrument observation layer `O_phi`.
   - Converged 12-chain preconditioned simplex slice MCMC (`max split-Rhat = 1.008 <= 1.01`, `min ESS = 4,206 >= 1,000`), amortized ILR Conditional Flow Posterior (~29x per-core speedup), MaxEnt (+Laplace), Deep Ensemble, and Prior-Only baselines across **Tests A–C** and **4-fold disjoint block cross-validation**.
   - Fixed-weak-subspace **Expected Information Gain (EIG)** and 40-replicate disjoint molecule recovery comparing standard 1D HOD IR (`0.005 bits`), THz donor–acceptor imbalance probes (`0.15–0.22 bits`), `x_H = 0.20` `H2O/D2O` isotope mixtures (`0.49 bits` pre-Fermi upper bound), and 2D-IR two-arm correlation readouts (`1.22 bits` at `tau = 0.015` idealized readout).
2. **Layer 2 (`cluster3d/`) — `SO(3)`-Equivariant 3D Local Solvation-Shell Flow Matching Prototype**:
   - 5-layer `SO(3)`-equivariant `PaiNN-Flow` conditional velocity field over 7-water local solvation shells cut from periodic liquid boxes (`N = 2,500` held-out test shells; `R^2 = 0.943`, field `MAE = 0.0020 a.u.`, equivariance error `7.4e-6 Å`, clash-free `98.3%`).

## Quick Reproduction

Requirements: Python 3.10+, `numpy`, `scipy`, `scikit-learn`, `torch`, `matplotlib`.

The conditional flows run on CUDA if available, otherwise on Apple-silicon MPS, otherwise on CPU. Set `WSB_DEVICE` (for example `cpu`, `cuda`, `cuda:1` or `mps`) to choose the device yourself.

```bash
# 1. Regenerate Layer-1 identifiability, calibration, shift & EIG figures from converged M9 cache:
python3 benchmark/make_figures.py

# 2. Regenerate Layer-2 3D equivariant solvation-shell figure from held-out evaluation cache:
python3 cluster3d/make_fig_3d.py

# 3. Re-run unified fixed-weak-subspace EIG & 40-replicate disjoint Water A vs Water B recovery (~45s):
#    writes benchmark/rerun_outputs/eig_c1_c2_unified.{json,npz}; the shipped files are not modified
python3 benchmark/run_eig_and_recovery.py

# 4. Full end-to-end re-training & converged MCMC benchmark across Tests A-C + 4-fold CV (~17 min on multi-core CPU):
#    writes benchmark/rerun_outputs/{metrics.json,plot_cache.npz}; the shipped caches are not modified
python3 benchmark/run_m9_benchmark.py

# Optional, after steps 3-4: redraw the Layer-1 figures from the re-run outputs (saved in benchmark/rerun_outputs/):
python3 benchmark/make_figures.py benchmark/rerun_outputs

# 5. Optional: re-train and re-evaluate the Layer-2 3D flow (45 epochs; a GPU is recommended):
#    writes cluster3d/rerun_outputs/{model_ema.pt,eval_samples.npz,metrics_3d.json}; the shipped files are not modified
python3 cluster3d/train_and_eval_3d.py
python3 cluster3d/make_fig_3d.py cluster3d/rerun_outputs
```

## Key Benchmark Summary (9-Sub-Motif Basis `M_9`)

| Benchmark Tier | Method | 90% Coverage (`pi` / `f_1-don`) | CRPS (`pi` / `f_1-don`) | Key Diagnostic |
|---|---|---|---|---|
| **Test A** (Matched basis, R+IR) | Flow (Exact MCMC) | `88.3% / 85.0%` (`89.2% / 86.5%`) | `0.0151 / 0.0337` | `sW2 = 0.0036` (split-chain floor `0.0029`); `dLPS = +1.19 nats` |
| **Test B Naive** (`sigma^2 I`, R -> R+IR) | Flow | `78.8% -> 70.6%` (`81.5% -> 76.0%`) | `0.0200 -> 0.0229` (`+14%` worse) | Overconfident multimodal degradation (`dLPS = -3.15 nats`) |
| **Test B + `Sigma_delta`** (Main, R -> R+IR) | Flow | `86.9% -> 86.4%` (`83.5% -> 84.0%`) | `0.0190 -> 0.0186` (`-2%`, safe) | `chi^2 = 0.953`, `sW2 = 0.0043` (floor `0.0037`), 4-fold CV `87.7% ± 1.7%` |
| **Test B Baselines** (R+IR, `+Sigma_delta`) | MaxEnt+Laplace | `36.9% / 44.0%` | `0.0305 / 0.0421` | Severe under-coverage along Modes A & B (`chi^2 = 1.28`) |
| **Test C** (Cross-env. shift, 4 stages) | Joint `O_phi + Sigma_delta` | `pi: 70.4%`, `n_HB: 64.0%`, `f_1-don: 58.0%` | — | `chi^2: 1.17 -> 7.67 -> 1.14 -> 0.94` (3/4 pass `chi^2`, 0/4 reach 90% cov.) |
| **Layer 2 3D Shell Flow** (`7 H2O`) | `PaiNN-Flow` | Clash-free: `98.3%` (MD `99.8%`) | Field `R^2 = 0.943`, `MAE = 0.0020 a.u.` | `q_tet W1 = 0.050` (`KS = 0.127`), sub-motif `TVD = 0.121` |

## License

Released under the [MIT License](LICENSE).
