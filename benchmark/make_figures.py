#!/usr/bin/env python3
"""
Step 3 (v4.1 — Zero-Collision Unified M9 Grant-Proposal Clarity at 17.8 cm Print Width):
Generates visually intuitive, 5-second-readable vector PDF & 300-dpi PNG figures on the unified
9-sub-motif basis (M_9):
  1. `fig2_b0_benchmark.{png,pdf}` (17.8 cm wide, 3 panels)
  2. `figB_calibration_shift.{png,pdf}` (17.8 cm wide, 3-step proposal narrative with dedicated
     inter-panel label gutter so zero text ever touches across panels!)
"""
import json
import os
import shutil
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from scipy.ndimage import label as cc_label
from scipy.stats import beta as sp_beta
from scipy.stats import gaussian_kde

warnings.filterwarnings("ignore", category=RuntimeWarning)

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIT_DIR = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 7.4,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.7,
    "ytick.labelsize": 6.7,
    "legend.fontsize": 6.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.75,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.7,
    "ytick.major.size": 2.7,
    "axes.grid": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLK = "#111111"
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_VERM = "#D55E00"
C_PURP = "#882255"
C_GRAY1 = "#4D4D4D"
C_GRAY2 = "#7F8790"
C_GRAY3 = "#B8C0C8"
C_BAND = "#EAEFF5"
C_PASS_BG = "#E6F4EA"
C_FAIL_BG = "#FCE8E6"


def _clopper_pearson_95(k_: float, n: int):
    k = int(round(k_))
    lo = 0.0 if k == 0 else float(sp_beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(sp_beta.ppf(0.975, k + 1, n - k))
    return lo * 100.0, hi * 100.0


def _draw_smooth_lcc_contour(
    ax, x, y, level_mass=0.90, bw_scale=1.28, color=C_BLUE, ls="-", lw=1.2, fill=False, alpha_fill=0.10, zorder=3
):
    pts = np.vstack([x, y])
    kde = gaussian_kde(pts)
    kde.set_bandwidth(kde.factor * bw_scale)
    pad_x = 0.30 * (np.percentile(x, 99) - np.percentile(x, 1) + 1e-3)
    pad_y = 0.30 * (np.percentile(y, 99) - np.percentile(y, 1) + 1e-3)
    gx = np.linspace(x.min() - pad_x, x.max() + pad_x, 120)
    gy = np.linspace(y.min() - pad_y, y.max() + pad_y, 120)
    GX, GY = np.meshgrid(gx, gy)
    Z = kde(np.vstack([GX.ravel(), GY.ravel()])).reshape(GX.shape)

    z_sorted = np.sort(Z.ravel())[::-1]
    cdf = np.cumsum(z_sorted)
    cdf /= cdf[-1]
    lvl = float(z_sorted[np.searchsorted(cdf, level_mass)])

    mask = Z >= lvl
    labeled, n_cc = cc_label(mask)
    if n_cc > 1:
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0
        main_id = int(np.argmax(sizes))
        Z_clean = np.where(labeled == main_id, Z, lvl * 0.999)
    else:
        Z_clean = Z

    if fill:
        ax.contourf(GX, GY, Z_clean, levels=[lvl, Z.max() * 1.01], colors=[color], alpha=alpha_fill, zorder=zorder - 1)
    ax.contour(GX, GY, Z_clean, levels=[lvl], colors=[color], linestyles=ls, linewidths=lw, zorder=zorder)


def make_fig2(m9: dict, pc9: dict):
    fig = plt.figure(figsize=(7.01, 3.16), facecolor="white")
    outer = GridSpec(
        1, 3, figure=fig, width_ratios=[1.05, 1.18, 1.06],
        left=0.075, right=0.988, bottom=0.165, top=0.770, wspace=0.36
    )

    grid = pc9["grid"]
    M = len(grid)
    modes = np.arange(1, 7)

    # ------------------------------------------------------------------
    # Panel (a): Water A (22.6%) vs Water B (31.4%) on M_9 + Calibrated Residual
    # ------------------------------------------------------------------
    gs_a = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[2.85, 1.15], hspace=0.11)
    ax_a = fig.add_subplot(gs_a[0])
    ax_res = fig.add_subplot(gs_a[1], sharex=ax_a)

    SR_A, SR_B = pc9["waterA_SR"], pc9["waterB_SR"]
    SI_A, SI_B = pc9["waterA_SI"], pc9["waterB_SI"]
    sig_cal_R = np.sqrt(np.diag(pc9["Sig_cR"]))
    sw_info = m9["deg_pair_88pct_swing"]

    ax_a.fill_between(grid, SR_A - sig_cal_R, SR_A + sig_cal_R, color=C_BAND, alpha=0.95, zorder=1)
    ax_a.plot(grid, SR_A, color=C_BLK, lw=1.25, ls="-", zorder=4, label="Water A (22.6% 1-don.)")
    ax_a.plot(grid, SR_B, color=C_PURP, lw=1.15, ls="--", zorder=5, label="Water B (31.4% 1-don.)")
    ir_sc = 0.72
    ax_a.plot(grid, ir_sc * SI_A, color=C_BLK, lw=0.85, ls="-", alpha=0.55, zorder=2)
    ax_a.plot(grid, ir_sc * SI_B, color=C_PURP, lw=0.85, ls=":", alpha=0.78, zorder=3)

    # Place curve labels cleanly in open white space away from traces!
    ax_a.text(3635, 0.77, "Raman", fontsize=6.4, fontweight="semibold", color=C_BLK, ha="left")
    ax_a.text(3205, 0.61, "IR (\u00d70.7)", fontsize=6.2, color="#444444", ha="right")
    ax_a.text(
        0.03, 0.95,
        rf"$\Delta\chi^2 = {sw_info['cal_dchi2_R']:.2f}$ (R), ${sw_info['cal_dchi2_J']:.2f}$ (R+IR)",
        transform=ax_a.transAxes, ha="left", va="top", fontsize=6.2, color="#222222",
    )

    ax_a.set_ylabel("Norm. intensity")
    ax_a.set_xlim(3000, 3800)
    ax_a.set_ylim(-0.04, 1.25)
    ax_a.set_yticks([0.0, 0.5, 1.0])
    ax_a.tick_params(labelbottom=False)
    ax_a.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.01), frameon=False,
        handlelength=1.35, handletextpad=0.35, labelspacing=0.18, fontsize=6.15
    )

    resid_cal = (SR_A - SR_B) / sig_cal_R
    sig_cal_I = np.sqrt(np.diag(pc9["Sig_cJ"])[M:])
    resid_cal_I = (SI_A - SI_B) / sig_cal_I
    thr = 1.0 / np.sqrt(M)
    ax_res.axhspan(-thr, thr, color=C_BAND, alpha=0.95)
    ax_res.axhline(0.0, color=C_GRAY2, ls=":", lw=0.65)
    ax_res.plot(grid, resid_cal, color="#222222", lw=0.95, label="R")
    ax_res.plot(grid, resid_cal_I, color=C_BLUE, lw=0.90, ls=":", label="IR")
    ax_res.text(3012, 0.14, rf"$\pm{thr:.2f}\sigma_{{\mathrm{{cal}}}}$ RMS", fontsize=5.5, color="#444444", ha="left", va="bottom")
    ax_res.text(3672, 0.23, "R", fontsize=5.7, fontweight="semibold", color="#222222", ha="left")
    ax_res.text(3545, 0.02, "IR", fontsize=5.7, fontweight="semibold", color=C_BLUE, ha="center")
    ax_res.set_ylim(-0.48, 0.39)
    ax_res.set_yticks([-0.3, 0.0, 0.3])
    ax_res.set_xticks([3000, 3200, 3400, 3600, 3800])
    ax_res.set_ylabel(r"$\Delta S/\sigma_{\mathrm{cal}}$", fontsize=6.7)
    ax_res.set_xlabel(r"Frequency $\omega$ ($\mathrm{cm}^{-1}$)")

    # ------------------------------------------------------------------
    # Panel (b): Contraction Ratio Across the 6 Structural Directions (M_9)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(outer[1])
    rho_mJ = pc9["rho_cal_mcmc_J"]
    rho_dJ = pc9["rho_cal_diff_J"]
    rho_dR = pc9["rho_cal_diff_R"]
    rho_meL = pc9["rho_cal_maxent_lap_R"]
    rho_vis4 = pc9["rho_vis4"]

    ax_b.axvspan(4.55, 6.48, color=C_BAND, alpha=0.80, zorder=0)
    ax_b.axhline(1.0, color=C_GRAY2, ls="--", lw=0.75)
    ax_b.text(0.72, 1.03, "1 = spectrum teaches nothing", fontsize=5.85, color="#444444", ha="left", va="bottom")

    dx_mJ = np.array([-0.05, -0.05, -0.05, -0.05, -0.15, -0.15])
    dx_dJ = np.array([+0.05, +0.05, +0.05, +0.05, +0.15, +0.15])
    dx_dR = np.array([0.0, 0.0, 0.0, 0.0, +0.05, +0.05])
    ax_b.plot(modes + dx_mJ, rho_mJ, "o-", color=C_BLK, mfc="white", mew=1.0, ms=4.2, lw=1.0, label="Exact MCMC (R+IR)", zorder=4)
    ax_b.plot(modes + dx_dJ, rho_dJ, "s-", color=C_BLUE, ms=3.9, lw=1.15, label="Generative flow (R+IR)", zorder=5)
    ax_b.plot(modes + dx_dR, rho_dR, "^:", color=C_BLUE, mfc="white", mew=0.9, ms=3.6, lw=0.85, alpha=0.80, label="Generative flow (R only)", zorder=3)
    ax_b.plot(modes, rho_meL, "D-.", color=C_GRAY1, mfc=C_GRAY3, mew=0.7, ms=3.8, lw=0.85, label="MaxEnt (+Laplace)", zorder=2)
    ax_b.plot(modes[4:] - 0.05, rho_vis4[4:], "s", color="#333333", mfc="white", mew=1.1, ms=4.5, zorder=6)

    ax_b.annotate(
        "Boundary-only\ncontrol", xy=(4.95, float(rho_vis4[4])), xytext=(3.10, 0.84),
        fontsize=5.85, color="#333333", ha="center", va="center", linespacing=1.08,
        arrowprops=dict(arrowstyle="-|>", color="#444444", lw=0.65, mutation_scale=5.5, shrinkB=3.0),
    )
    ax_b.text(6.42, 1.14, "Deep Ensemble > 1.4 \u2191", ha="right", va="bottom", fontsize=5.95, color=C_VERM)
    ax_b.text(
        5.52, 0.10, "Unresolved\nModes A & B", fontsize=6.1, fontweight="semibold",
        color="#333333", ha="center", va="bottom", linespacing=1.12
    )

    ax_b.set_xticks(modes)
    ax_b.set_xticklabels(["1", "2", "3", "4", "5\n(A)", "6\n(B)"], fontsize=6.5)
    ax_b.set_xlabel("Structural direction (best \u2192 worst constrained)")
    ax_b.set_ylabel("Remaining uncertainty (post. \u00f7 prior)")
    ax_b.set_xlim(0.62, 6.48)
    ax_b.set_ylim(-0.03, 1.26)
    ax_b.legend(
        loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=2, frameon=False,
        fontsize=5.95, handlelength=1.25, columnspacing=0.70, handletextpad=0.28, labelspacing=0.20
    )

    # ------------------------------------------------------------------
    # Panel (c): Direct Physical Plane (<n_HB>, Single-Donor %) — Zero Spine Crossings!
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(outer[2])
    mol_nhb = pc9["mol_nhb"]
    f1_vec = pc9["f1_vec"]

    def to_phys(pi_arr):
        nhb = pi_arr @ mol_nhb
        f1 = (pi_arr @ f1_vec) * 100.0
        return nhb, f1

    x_pr, y_pr = to_phys(pc9["ab_prior"])
    x_fl, y_fl = to_phys(pc9["ab_flow_J"])
    x_mc, y_mc = to_phys(pc9["ab_mcmc_J"])
    x_me, y_me = to_phys(pc9["ab_maxent_J"])
    x_A, y_A = to_phys(pc9["waterA_pi"])
    x_B, y_B = to_phys(pc9["waterB_pi"])

    _draw_smooth_lcc_contour(ax_c, x_pr, y_pr, 0.90, bw_scale=1.25, color=C_GRAY3, ls="-", lw=0.95, fill=True, alpha_fill=0.14, zorder=1)
    ax_c.scatter(x_fl[:300], y_fl[:300], s=3.5, color=C_BLUE, alpha=0.16, edgecolors="none", rasterized=True, zorder=2)
    _draw_smooth_lcc_contour(ax_c, x_fl, y_fl, 0.90, bw_scale=1.25, color=C_BLUE, ls="-", lw=1.30, fill=True, alpha_fill=0.11, zorder=4)
    _draw_smooth_lcc_contour(ax_c, x_mc, y_mc, 0.90, bw_scale=1.25, color=C_BLK, ls="--", lw=1.05, fill=False, zorder=5)

    ax_c.scatter([x_me], [y_me], s=30, marker="D", color="white", edgecolors=C_GRAY1, lw=1.0, zorder=7)
    ax_c.scatter([x_A], [y_A], s=36, marker="o", color=C_BLK, edgecolors="white", lw=0.6, zorder=8)
    ax_c.scatter([x_B], [y_B], s=38, marker="D", color=C_PURP, edgecolors="white", lw=0.6, zorder=8)

    # Place all 3 labels strictly inside the interior [2.76, 3.92] box!
    ax_c.annotate(
        "Water B\n(31.4%)", xy=(x_B, y_B), xytext=(2.82, 36.5),
        fontsize=6.0, fontweight="semibold", color=C_PURP, ha="left", va="center", linespacing=1.05,
        arrowprops=dict(arrowstyle="-|>", color=C_PURP, lw=0.7, mutation_scale=5.5, shrinkB=3.0),
    )
    ax_c.annotate(
        "Water A\n(22.6%)", xy=(x_A, y_A), xytext=(2.82, 16.5),
        fontsize=6.0, fontweight="semibold", color=C_BLK, ha="left", va="center", linespacing=1.05,
        arrowprops=dict(arrowstyle="-|>", color=C_BLK, lw=0.7, mutation_scale=5.5, shrinkB=3.0),
    )
    ax_c.annotate(
        "MaxEnt\n(1 point)", xy=(x_me, y_me), xytext=(3.60, 17.5),
        fontsize=5.85, color=C_GRAY1, ha="left", va="center", linespacing=1.05,
        arrowprops=dict(arrowstyle="-", color=C_GRAY1, lw=0.65, shrinkB=2.5),
    )

    c_handles = [
        Line2D([0], [0], color=C_GRAY3, lw=1.1, ls="-", label="Prior (90%)"),
        Line2D([0], [0], color=C_BLUE, lw=1.3, ls="-", label="Flow (90%)"),
        Line2D([0], [0], color=C_BLK, lw=1.05, ls="--", label="MCMC (90%)"),
    ]
    ax_c.legend(
        handles=c_handles, loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=2,
        frameon=False, fontsize=5.95, handlelength=1.15, columnspacing=0.65, handletextpad=0.28, labelspacing=0.18
    )

    ax_c.set_xlim(2.74, 3.98)
    ax_c.set_xticks([2.9, 3.2, 3.5, 3.8])
    ax_c.set_ylim(2.5, 51.5)
    ax_c.set_yticks([10, 20, 30, 40])
    ax_c.set_xlabel(r"Mean H-bonds / molecule $\langle n_{\mathrm{HB}}\rangle$")
    ax_c.set_ylabel("Single-donor molecules (%)")

    bb_a = ax_a.get_position()
    bb_b = ax_b.get_position()
    bb_c = ax_c.get_position()
    y_hdr = 0.935
    fig.text(bb_a.x0 - 0.058, y_hdr, "(a)", fontsize=8.5, fontweight="bold", ha="left", va="bottom", color=C_BLK)
    fig.text(bb_a.x0 - 0.020, y_hdr, "9-pt 1-donor swing, same spectra", fontsize=7.1, fontweight="bold", ha="left", va="bottom", color=C_BLK)

    fig.text(bb_b.x0 - 0.052, y_hdr, "(b)", fontsize=8.5, fontweight="bold", ha="left", va="bottom", color=C_BLK)
    fig.text(bb_b.x0 - 0.015, y_hdr, "Only ~3 of 6 directions pinned down", fontsize=7.1, fontweight="bold", ha="left", va="bottom", color=C_BLK)

    fig.text(bb_c.x0 - 0.052, y_hdr, "(c)", fontsize=8.5, fontweight="bold", ha="left", va="bottom", color=C_BLK)
    fig.text(bb_c.x0 - 0.015, y_hdr, "Flow matches MCMC on blind ridge", fontsize=7.1, fontweight="bold", ha="left", va="bottom", color=C_BLK)

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(BENCH_DIR, f"fig2_b0_benchmark.{ext}"), bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print("Saved zero-collision M9 fig2_b0_benchmark.png and .pdf")


def make_figB(m9: dict, pc9: dict, eig_u: dict):
    fig = plt.figure(figsize=(7.01, 3.08), facecolor="white")
    # Explicit 4-slot GridSpec: slot 2 is a dedicated gutter for c1's left y-tick labels so (b) and (c) NEVER collide!
    outer = GridSpec(
        1, 4, figure=fig, width_ratios=[0.92, 1.12, 0.34, 1.96],
        left=0.068, right=0.990, bottom=0.185, top=0.805, wspace=0.33
    )

    # ==================================================================
    # Panel (a): Slopegraph — Naive IR Fusion Hurts; Calibration Stays Honest
    # ==================================================================
    ax_a = fig.add_subplot(outer[0])
    b95 = m9["fig3a_cov_boot95"]
    nR, nJ = b95["naive_R"], b95["naive_J"]
    cR, cJ = b95["cal_R"], b95["cal_J"]

    cr_nR = m9["testB_naive_R"]["diff_cal"]["pi_crps_mean"]
    cr_nJ = m9["testB_naive_J"]["diff_cal"]["pi_crps_mean"]
    cr_cR = m9["testB_cal_R"]["diff_cal"]["pi_crps_mean"]
    cr_cJ = m9["testB_cal_J"]["diff_cal"]["pi_crps_mean"]
    pct_n = (cr_nJ - cr_nR) / cr_nR * 100.0
    pct_c = (cr_cJ - cr_cR) / cr_cR * 100.0

    ax_a.axhspan(85.0, 92.0, color="#E4F1EE", alpha=0.88, zorder=0)
    ax_a.axhline(90.0, color=C_GRAY1, ls="--", lw=0.80, zorder=1)
    ax_a.text(-0.48, 93.0, "Target 90% (gate: 85\u201392%)", fontsize=5.7, color="#2D5A4C", ha="left", va="bottom")

    xs = np.array([0.0, 1.0])
    ax_a.errorbar(
        xs - 0.02, [nR[0], nJ[0]],
        yerr=[[nR[0] - nR[1], nJ[0] - nJ[1]], [nR[2] - nR[0], nJ[2] - nJ[0]]],
        fmt="o-", color=C_VERM, lw=1.55, ms=4.6, capsize=2.3, elinewidth=0.85, zorder=4
    )
    ax_a.errorbar(
        xs + 0.02, [cR[0], cJ[0]],
        yerr=[[cR[0] - cR[1], cJ[0] - cJ[1]], [cR[2] - cR[0], cJ[2] - cJ[0]]],
        fmt="s-", color=C_BLUE, lw=1.60, ms=4.4, capsize=2.3, elinewidth=0.85, zorder=5
    )

    # Clean endpoint callouts: blue placed cleanly outside squares inside wide [-0.52, 1.52] bounds!
    ax_a.text(-0.10, cR[0] + 0.1, f"{cR[0]:.1f}%", fontsize=5.85, fontweight="bold", color=C_BLUE, ha="right", va="center")
    ax_a.text(1.13, cJ[0] + 0.1, f"{cJ[0]:.1f}%", fontsize=5.85, fontweight="bold", color=C_BLUE, ha="left", va="center")
    ax_a.text(-0.02, nR[1] - 0.8, f"{nR[0]:.1f}%", fontsize=5.85, fontweight="bold", color=C_VERM, ha="center", va="top")
    ax_a.text(0.98, nJ[1] - 0.8, f"{nJ[0]:.1f}%", fontsize=5.85, fontweight="bold", color=C_VERM, ha="center", va="top")

    # Place curve labels cleanly clear of all error bars!
    ax_a.text(
        0.52, 84.0,
        f"+ Discrepancy $\\Sigma_\\delta$\n(error {pct_c:+.0f}%, safe)",
        fontsize=5.7, color=C_BLUE, fontweight="semibold", ha="center", va="top", linespacing=1.08
    )
    ax_a.text(
        0.40, 62.6,
        f"Standard (naive)\n(error {pct_n:+.0f}%, worse)",
        fontsize=5.7, color=C_VERM, fontweight="semibold", ha="center", va="bottom", linespacing=1.08
    )

    ax_a.set_xlim(-0.54, 1.54)
    ax_a.set_ylim(61.5, 98.0)
    ax_a.set_xticks([0.0, 1.0])
    ax_a.set_xticklabels(["Raman\nonly", "Raman\n+ IR"], fontsize=6.6)
    ax_a.set_yticks([65, 70, 75, 80, 85, 90, 95])
    ax_a.set_ylabel("Truth inside 90% interval (%)")

    # ==================================================================
    # Panel (b): Two-Tier Aligned Fit Chips + H-Bond Coverage Bars (Test C on M_9)
    # ==================================================================
    gs_b = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[0.28, 1.0], hspace=0.08)
    ax_chip = fig.add_subplot(gs_b[0])
    ax_bar = fig.add_subplot(gs_b[1])

    sh = m9["env_shift_stress_test"]
    n_sh = sh["n_cases"]
    stages = [
        ("Bulk basis,\nno drift", "pure_env_shift", True),
        ("Drift,\nraw", "env_plus_nuisance_no_O_phi", True),
        ("+ instr.\nmodel", "env_plus_nuisance_joint_O_phi", False),
        ("+ instr.\n+ $\\Sigma_\\delta$", "env_plus_nuisance_joint_O_phi_plus_Sigma_delta", False),
    ]
    xb = np.arange(4)
    nhb_cov, nhb_lo, nhb_hi, f1_cov, chi2s = [], [], [], [], []
    for _, k, has_sp in stages:
        dd = sh[k]
        pn = dd["cal"]["n_hb_cov90"] * 100.0
        pf = dd["cal"]["f_1don_cov90"] * 100.0
        lo, hi = _clopper_pearson_95(pn * n_sh / 100.0, n_sh)
        nhb_cov.append(pn)
        nhb_lo.append(pn - lo)
        nhb_hi.append(hi - pn)
        f1_cov.append(pf)
        chi2s.append(dd["spec"]["posterior_predictive_chi2"] if has_sp else dd["diag"]["posterior_predictive_chi2"])

    ax_chip.axis("off")
    ax_chip.set_xlim(-0.56, 3.68)
    ax_chip.set_ylim(0.0, 1.0)
    ax_chip.text(-0.54, 0.88, r"Fit test $\chi^2$ (pass: 0.7–1.5):", fontsize=5.75, color="#333333", ha="left", va="center")
    for i, ch2 in enumerate(chi2s):
        passed = 0.7 <= ch2 <= 1.5
        bg = C_PASS_BG if passed else C_FAIL_BG
        fg = "#137333" if passed else "#B3261E"
        lbl_chip = rf"$\checkmark$ {ch2:.2f}" if passed else rf"$\times$ {ch2:.2f}"
        pill = FancyBboxPatch(
            (xb[i] - 0.39, 0.05), 0.78, 0.56,
            boxstyle="round,pad=0.02,rounding_size=0.10",
            facecolor=bg, edgecolor=fg, linewidth=0.65
        )
        ax_chip.add_patch(pill)
        ax_chip.text(xb[i], 0.33, lbl_chip, ha="center", va="center", fontsize=5.65, fontweight="bold", color=fg)

    ax_bar.axhline(90.0, color=C_GRAY1, ls="--", lw=0.80, zorder=1)
    ax_bar.text(-0.50, 92.2, "Target 90%", fontsize=5.65, color="#333333", ha="left", va="bottom")

    # Unified C_BLUE for ALL H-bond count bars & 0% labels (zero confusion with vermilion gap bracket!)
    for i in range(4):
        if nhb_cov[i] > 0:
            ax_bar.bar(
                [xb[i]], [nhb_cov[i]], width=0.50, color=C_BLUE, alpha=0.88,
                edgecolor=C_BLK, lw=0.55, zorder=3
            )
            ax_bar.errorbar(
                [xb[i]], [nhb_cov[i]], yerr=[[nhb_lo[i]], [nhb_hi[i]]],
                fmt="none", ecolor=C_BLK, elinewidth=0.75, capsize=2.0, zorder=4
            )
        else:
            ax_bar.errorbar([xb[i]], [0.0], yerr=[[0.0], [nhb_hi[i]]], fmt="none", ecolor=C_BLUE, elinewidth=0.85, capsize=1.8, zorder=4)
            y_zero_lbl = 8.5 if f1_cov[i] < 10 else 5.5
            ax_bar.text(xb[i], y_zero_lbl, "0%", ha="center", va="bottom", fontsize=5.85, fontweight="bold", color=C_BLUE)

    ax_bar.plot(xb, f1_cov, "D:", color=C_PURP, mfc="white", mew=1.0, ms=3.7, lw=0.8, zorder=5, label="1-donor %")
    ax_bar.bar([0], [0], width=0.50, color=C_BLUE, alpha=0.88, edgecolor=C_BLK, lw=0.55, label="H-bond count")

    # Gap bracket cleanly above Stage 4 bar & well clear of Stage 4's 73% upper whisker cap!
    top4 = nhb_cov[3]
    bx_br = 3.42
    ax_bar.plot([3.30, bx_br, bx_br, 3.30], [top4, top4, 90.0, 90.0], color=C_VERM, lw=0.95, zorder=5)
    ax_bar.text(
        2.92, 81.8,
        "Gap to close\n(M13\u2013M18)",
        fontsize=5.45, fontweight="semibold", color=C_VERM, ha="right", va="center", linespacing=1.04
    )

    ax_bar.set_xlim(-0.56, 3.68)
    ax_bar.set_ylim(0, 104)
    ax_bar.set_yticks([0, 30, 60, 90])
    ax_bar.set_xticks(xb)
    ax_bar.set_xticklabels([s[0] for s in stages], fontsize=5.85)
    ax_bar.set_ylabel("Structure in 90% CI (%)")
    ax_bar.legend(
        loc="upper left", bbox_to_anchor=(-0.03, 0.89), frameon=False,
        fontsize=5.45, handlelength=1.0, handletextpad=0.25, labelspacing=0.16
    )

    # ==================================================================
    # Panel (c): Twin Aligned 5-Row Follow-On Design (slot 3, with slot 2 gutter!)
    # ==================================================================
    gs_c = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[3], width_ratios=[1.00, 1.15], wspace=0.18)
    ax_c1 = fig.add_subplot(gs_c[0])
    ax_c2 = fig.add_subplot(gs_c[1], sharey=ax_c1)

    eg = eig_u["eig"]
    rc = eig_u["recovery"]
    rows = [
        ("+ Standard HOD IR", eg["hod_ir"]["weak2d"], None, "hod_r_ir", C_GRAY2, False, ""),
        ("+ THz $|n_D - n_A|$", eg["thz_abs"]["tau_0.015"]["weak2d"],
         (eg["thz_abs"]["tau_0.04"]["weak2d"], eg["thz_abs"]["tau_0.01"]["weak2d"]), "thz_abs", "#7FB3D5", False, "A"),
        ("+ THz imb. pop.", eg["thz_pop"]["tau_0.015"]["weak2d"],
         (eg["thz_pop"]["tau_0.04"]["weak2d"], eg["thz_pop"]["tau_0.01"]["weak2d"]), "thz_pop", "#3B8EC2", False, "A+B"),
        ("+ H$_2$O/D$_2$O (20% H)", eg["isomix_xH020"]["weak2d"], None, "isomix_xH020", C_BLUE, True, "A+B"),
        ("+ 2D-IR 2-arm corr.", eg["2dir_cov"]["tau_0.015"]["weak2d"],
         (eg["2dir_cov"]["tau_0.04"]["weak2d"], eg["2dir_cov"]["tau_0.01"]["weak2d"]), "2dir_cov", C_TEAL, True, "A+B"),
    ]
    y_pos = np.arange(len(rows))[::-1]

    for yi, (lbl, val, wh, rkey, col, hatched, badge) in zip(y_pos, rows):
        disp_v = max(val, 0.025)
        ax_c1.barh(
            [yi], [disp_v], height=0.56,
            facecolor=col if not hatched else "white",
            edgecolor=col if hatched else C_BLK,
            hatch="///" if hatched else None,
            alpha=0.92 if not hatched else 1.0,
            lw=0.85 if hatched else 0.55, zorder=3
        )
        if wh is not None:
            ax_c1.plot([wh[0], wh[1]], [yi, yi], color=C_BLK, lw=0.85, zorder=4)
            ax_c1.plot([wh[0], wh[0]], [yi - 0.11, yi + 0.11], color=C_BLK, lw=0.75, zorder=4)
            ax_c1.plot([wh[1], wh[1]], [yi - 0.11, yi + 0.11], color=C_BLK, lw=0.75, zorder=4)
            tx_x = wh[1] + 0.05
        else:
            tx_x = disp_v + 0.05

        if val < 0.02:
            ax_c1.text(tx_x + 0.02, yi, "\u2248 0 bits", va="center", ha="left", fontsize=5.65, color="#444444")
        else:
            b_str = f" [{badge}]" if badge else ""
            ax_c1.text(tx_x, yi, f"{val:.2f}{b_str}", va="center", ha="left", fontsize=5.65, fontweight="semibold" if val > 0.4 else "normal", color="#222222")

    ax_c1.set_yticks(y_pos)
    ax_c1.set_yticklabels([r[0] for r in rows], fontsize=6.0)
    ax_c1.set_xlim(0.0, 2.52)
    ax_c1.set_xticks([0.0, 0.5, 1.0, 1.5])
    ax_c1.set_ylim(-0.58, 4.78)
    ax_c1.set_xlabel("Hidden-mode info (bits)")

    h_leg = [
        Patch(facecolor="#3B8EC2", edgecolor=C_BLK, lw=0.55, label="Simulated"),
        Patch(facecolor="white", edgecolor=C_BLUE, hatch="///", lw=0.85, label="Upper bound"),
    ]
    ax_c1.legend(
        handles=h_leg, loc="lower left", bbox_to_anchor=(-0.04, 1.00), ncol=2,
        frameon=False, fontsize=5.55, handlelength=1.05, columnspacing=0.55, handletextpad=0.25
    )

    tA, tB = 22.6, 31.4
    ax_c2.axvline(tA, color=C_BLK, ls="--", lw=0.85, zorder=1)
    ax_c2.axvline(tB, color=C_PURP, ls="--", lw=0.85, zorder=1)
    ax_c2.text(tA - 0.75, 4.56, "True A", fontsize=5.5, fontweight="bold", color=C_BLK, ha="right", va="bottom")
    ax_c2.text(tB + 0.75, 4.56, "True B", fontsize=5.5, fontweight="bold", color=C_PURP, ha="left", va="bottom")

    verdicts = ["blind", "B-blind", "weak", "partial", "resolved"]
    for yi, (_, _, _, rkey, _, _, _), verd in zip(y_pos, rows, verdicts):
        dA = rc["WaterA"][rkey]
        dB = rc["WaterB"][rkey]
        ax_c2.plot([dA["med_q05_pct"], dA["med_q95_pct"]], [yi + 0.13, yi + 0.13], color=C_BLK, lw=1.15, zorder=3)
        ax_c2.scatter([dA["med_of_med_pct"]], [yi + 0.13], marker="o", s=15, color=C_BLK, zorder=4)
        ax_c2.plot([dB["med_q05_pct"], dB["med_q95_pct"]], [yi - 0.13, yi - 0.13], color=C_PURP, lw=1.15, zorder=3)
        ax_c2.scatter([dB["med_of_med_pct"]], [yi - 0.13], marker="D", s=14, color=C_PURP, zorder=4)

        v_col = C_TEAL if verd == "resolved" else (C_BLUE if verd == "partial" else "#666666")
        v_wt = "bold" if verd == "resolved" else "normal"
        ax_c2.text(35.5, yi, verd, va="center", ha="left", fontsize=5.65, fontweight=v_wt, color=v_col)

    w_leg = [
        Line2D([0], [0], marker="o", color=C_BLK, lw=1.1, ms=3.6, label="Water A"),
        Line2D([0], [0], marker="D", color=C_PURP, lw=1.1, ms=3.4, label="Water B (90% CI)"),
    ]
    ax_c2.legend(
        handles=w_leg, loc="lower left", bbox_to_anchor=(0.0, 1.00), ncol=2,
        frameon=False, fontsize=5.55, handlelength=1.0, columnspacing=0.50, handletextpad=0.25
    )

    ax_c2.tick_params(labelleft=False)
    ax_c2.set_xlim(12.0, 44.8)
    ax_c2.set_xticks([15, 22.6, 31.4, 38])
    ax_c2.set_xticklabels(["15", "22.6", "31.4", "38"], fontsize=6.1)
    ax_c2.set_xlabel("Single-donor %")

    bb_a = ax_a.get_position()
    bb_b = ax_chip.get_position()
    bb_c1 = ax_c1.get_position()
    y_hdr = 0.935
    fig.text(bb_a.x0 - 0.054, y_hdr, "(a)", fontsize=8.4, fontweight="bold", ha="left", va="bottom", color=C_BLK)
    fig.text(bb_a.x0 - 0.020, y_hdr, "Naive IR hurts; $\\Sigma_\\delta$ stays safe", fontsize=6.75, fontweight="bold", ha="left", va="bottom", color=C_BLK)

    fig.text(bb_b.x0 - 0.036, y_hdr, "(b)", fontsize=8.4, fontweight="bold", ha="left", va="bottom", color=C_BLK)
    fig.text(bb_b.x0 - 0.004, y_hdr, "Good fit \u2260 right structure", fontsize=6.75, fontweight="bold", ha="left", va="bottom", color=C_BLK)

    fig.text(bb_c1.x0 - 0.112, y_hdr, "(c)", fontsize=8.4, fontweight="bold", ha="left", va="bottom", color=C_BLK)
    fig.text(bb_c1.x0 - 0.078, y_hdr, "Which next measurement breaks the 1D blind spot?", fontsize=6.85, fontweight="bold", ha="left", va="bottom", color=C_BLK)

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(BENCH_DIR, f"figB_calibration_shift.{ext}"), bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print("Saved zero-collision M9 figB_calibration_shift.png and .pdf")


def main():
    m9_path = os.path.join(BENCH_DIR, "metrics.json")
    pc9_path = os.path.join(BENCH_DIR, "plot_cache.npz")
    eig_path = os.path.join(BENCH_DIR, "eig_c1_c2_unified.json")
    with open(m9_path) as f:
        m9 = json.load(f)
    pc9 = dict(np.load(pc9_path, allow_pickle=True))
    with open(eig_path) as f:
        eig_u = json.load(f)

    make_fig2(m9, pc9)
    make_figB(m9, pc9, eig_u)


if __name__ == "__main__":
    main()
