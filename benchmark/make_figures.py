#!/usr/bin/env python3
"""
Step 3 (v5 — Nature/Science Production Layout on Fixed 7.01-in Canvas, Zero Tight-BBox Drift):
  1. `fig2_b0_benchmark.{png,pdf}` (7.01 x 2.80 in):
     - Spine-anchored `(a)`, `(b)`, `(c)` headers (`pad_pt = 5.5 pt`) on one exact row baseline.
     - Explicit inside-empty-corner legends in every panel defining every curve, marker, and band.
  2. `figB_calibration_shift.{png,pdf}` (7.01 x 4.58 in — Spacious 2-Row Layout!):
     - Row 1: Wide `(a)` slopegraph with explicit 3-entry Blue/Orange/Target legend (zero text between
       error bars!) + Wide `(b)` aligned fit-chip strip & grouped H-bond / Single-donor bars (zig-zag
       line removed, explicit 2-entry legend, dedicated right gap-bracket column).
     - Row 2: Full-width `(c)` (`c1` EIG bars + `c2` Water A vs Water B 90% posterior intervals +
       dedicated `Verdict` column) with explicit top legends and zero collisions.
"""
import json
import os
import sys
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.transforms import blended_transform_factory, offset_copy
from scipy.ndimage import label as cc_label
from scipy.stats import beta as sp_beta
from scipy.stats import gaussian_kde

warnings.filterwarnings("ignore", category=RuntimeWarning)

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "mathtext.default": "regular",
    "font.size": 7.0,
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.3,
    "ytick.labelsize": 6.3,
    "legend.fontsize": 6.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#1A1A1A",
    "axes.linewidth": 0.65,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.pad": 2.0,
    "ytick.major.pad": 2.0,
    "axes.labelpad": 2.8,
    "axes.unicode_minus": True,
    "axes.grid": False,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLK = "#1A1A1A"
C_BLUE = "#0072B2"     # Proposed calibrated Generative Flow / +Sigma_delta
C_ORANGE = "#D55E00"   # Naive independent noise / failure warning
C_WINE = "#8E2C5E"     # Water B / single-donor %
C_GREEN = "#009E73"    # Resolved 2D-IR / pass
C_GRAY1 = "#4A525A"
C_GRAY2 = "#7B848E"
C_GRAY3 = "#B8C0C8"
C_BAND = "#EAEFF5"


def ax_in(fig, x0, y0, w, h):
    W, H = fig.get_size_inches()
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H])


def header(fig, ax, letter, x_in, title=None, pad_pt=5.5):
    tr = blended_transform_factory(fig.dpi_scale_trans, ax.transAxes)
    tr = offset_copy(tr, fig=fig, y=pad_pt, units="points")
    ax.text(x_in, 1.0, letter, transform=tr, ha="left", va="baseline",
            fontsize=8.2, fontweight="bold", color=C_BLK, clip_on=False)
    if title:
        ax.text(x_in + 0.21, 1.0, title, transform=tr, ha="left", va="baseline",
                fontsize=7.2, fontweight="bold", color=C_BLK, clip_on=False)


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


def make_fig2(m9: dict, pc9: dict, out_dir: str):
    W, H = 7.01, 2.80
    fig = plt.figure(figsize=(W, H), facecolor="white")

    # Exact physical-inch panel coordinates: all 3 tops at y = 2.50 in (header baseline = 2.50 in + 5.5 pt)!
    ax_a = ax_in(fig, 0.50, 1.18, 1.74, 1.32)
    ax_res = ax_in(fig, 0.50, 0.46, 1.74, 0.62)
    ax_b = ax_in(fig, 2.82, 0.46, 1.86, 2.04)
    ax_c = ax_in(fig, 5.22, 0.46, 1.68, 2.04)

    grid = pc9["grid"]
    M = len(grid)
    modes = np.arange(1, 7)

    # ------------------------------------------------------------------
    # Panel (a): Water A (22.6%) vs Water B (31.4%) + Calibrated Residual
    # ------------------------------------------------------------------
    SR_A, SR_B = pc9["waterA_SR"], pc9["waterB_SR"]
    SI_A, SI_B = pc9["waterA_SI"], pc9["waterB_SI"]
    sig_cal_R = np.sqrt(np.diag(pc9["Sig_cR"]))
    sw_info = m9["deg_pair_88pct_swing"]

    ax_a.fill_between(grid, SR_A - sig_cal_R, SR_A + sig_cal_R, color=C_BAND, alpha=0.95, zorder=1)
    ax_a.plot(grid, SR_A, color=C_BLK, lw=1.25, ls="-", zorder=4)
    ax_a.plot(grid, SR_B, color=C_WINE, lw=1.15, ls="--", zorder=5)
    ir_sc = 0.68
    ax_a.plot(grid, ir_sc * SI_A, color=C_BLK, lw=0.85, ls="-", alpha=0.60, zorder=2)
    ax_a.plot(grid, ir_sc * SI_B, color=C_WINE, lw=0.85, ls="--", alpha=0.80, zorder=3)

    ax_a.text(3662, 0.76, "Raman", fontsize=6.1, color="#222222", ha="left")
    ax_a.text(3210, 0.56, "IR (\u00d70.68)", fontsize=6.0, color="#444444", ha="right")

    a_handles = [
        Line2D([0], [0], color=C_BLK, lw=1.25, ls="-", label="Water A (22.6%)"),
        Line2D([0], [0], color=C_WINE, lw=1.15, ls="--", label="Water B (31.4%)"),
        Patch(facecolor=C_BAND, edgecolor="#CED6E0", lw=0.5, label=r"$\pm 1\sigma_{\mathrm{cal}}$ band"),
    ]
    leg_a = ax_a.legend(
        handles=a_handles, loc="upper left", bbox_to_anchor=(-0.01, 1.01),
        frameon=False, fontsize=5.75, handlelength=1.25, handletextpad=0.32, labelspacing=0.18,
        title=rf"$\Delta\chi^2 = {sw_info['cal_dchi2_R']:.2f}$ (R), ${sw_info['cal_dchi2_J']:.2f}$ (R+IR)",
        title_fontsize=5.75,
    )
    leg_a._legend_box.align = "left"

    ax_a.set_ylabel("Norm. intensity")
    ax_a.set_xlim(3000, 3800)
    ax_a.set_ylim(-0.04, 1.38)
    ax_a.set_yticks([0.0, 0.5, 1.0])
    ax_a.set_xticks([3000, 3400, 3800])
    ax_a.tick_params(labelbottom=False)
    header(fig, ax_a, "(a)", 0.03, "9-point swing, same spectra")

    resid_cal = (SR_A - SR_B) / sig_cal_R
    sig_cal_I = np.sqrt(np.diag(pc9["Sig_cJ"])[M:])
    resid_cal_I = (SI_A - SI_B) / sig_cal_I
    thr = 1.0 / np.sqrt(M)
    ax_res.axhspan(-thr, thr, color=C_BAND, alpha=0.95, zorder=0)
    ax_res.axhline(0.0, color=C_GRAY3, ls=":", lw=0.6)
    ax_res.plot(grid, resid_cal, color=C_BLK, lw=0.95, label="Raman")
    ax_res.plot(grid, resid_cal_I, color=C_BLUE, lw=0.90, ls="--", label="IR")
    ax_res.legend(
        loc="upper left", bbox_to_anchor=(-0.01, 1.05), ncol=2, frameon=False,
        fontsize=5.6, handlelength=1.1, columnspacing=0.65, handletextpad=0.25
    )
    ax_res.text(3015, -0.43, rf"shaded: $\pm{thr:.2f}\sigma_{{\mathrm{{cal}}}}$ RMS", fontsize=5.4, color="#555555", ha="left", va="bottom")
    ax_res.set_xlim(3000, 3800)
    ax_res.set_ylim(-0.50, 0.50)
    ax_res.set_yticks([-0.4, 0.0, 0.4])
    ax_res.set_xticks([3000, 3400, 3800])
    ax_res.set_ylabel(r"$\Delta S/\sigma_{\mathrm{cal}}$")
    ax_res.set_xlabel(r"Frequency $\omega$ (cm$^{-1}$)")
    ax_a.yaxis.set_label_coords(-0.215, 0.5)
    ax_res.yaxis.set_label_coords(-0.215, 0.5)

    # ------------------------------------------------------------------
    # Panel (b): Contraction Ratio Across 6 Directions (Explicit 6-Item Legend Inside Lower Right!)
    # ------------------------------------------------------------------
    rho_mJ = pc9["rho_cal_mcmc_J"]
    rho_dJ = pc9["rho_cal_diff_J"]
    rho_dR = pc9["rho_cal_diff_R"]
    rho_meL = pc9["rho_cal_maxent_lap_R"]
    rho_vis4 = pc9["rho_vis4"]

    ax_b.axvspan(4.55, 6.45, color=C_BAND, alpha=0.80, zorder=0)
    ax_b.axhline(1.0, color=C_GRAY2, ls="--", lw=0.70)
    ax_b.text(0.68, 1.03, "1 = data teach nothing", fontsize=5.7, style="italic", color="#555555", ha="left", va="bottom")
    ax_b.text(5.50, 1.15, "A, B unresolved", fontsize=5.8, color="#333333", ha="center", va="bottom")

    # Uniform horizontal dodge across all x so markers never stack!
    ax_b.plot(modes - 0.11, rho_mJ, "o-", color=C_BLK, mfc="white", mew=0.95, ms=3.9, lw=0.95, label="Exact MCMC (R+IR)", zorder=4)
    ax_b.plot(modes + 0.11, rho_dJ, "s-", color=C_BLUE, ms=3.7, lw=1.10, label="Flow (R+IR)", zorder=5)
    ax_b.plot(modes + 0.03, rho_dR, "^:", color=C_BLUE, mfc="white", mew=0.85, ms=3.5, lw=0.85, label="Flow (R only)", zorder=3)
    ax_b.plot(modes - 0.03, rho_meL, "D-.", color=C_GRAY1, mfc=C_GRAY3, mew=0.65, ms=3.6, lw=0.85, label="MaxEnt + Laplace", zorder=2)
    ax_b.plot(modes[4:] - 0.03, rho_vis4[4:], "s", color="#333333", mfc="white", mew=1.05, ms=4.4, ls="none", label="Boundary-only ctrl.", zorder=6)
    # Clipped top-edge triangles showing Deep Ensemble off-scale (>1.3 on all 6 modes!)
    ax_b.scatter(modes, np.full(6, 1.24), marker="^", s=16, color=C_ORANGE, clip_on=False, zorder=6, label="Deep Ens. (>1.3, off)")

    ax_b.set_xticks(modes)
    ax_b.set_xticklabels(["1", "2", "3", "4", "5(A)", "6(B)"])
    ax_b.set_xlabel("Structural direction (best \u2192 worst)")
    ax_b.set_ylabel("Remaining uncertainty (post. \u00f7 prior)")
    ax_b.set_xlim(0.58, 6.45)
    ax_b.set_ylim(-0.02, 1.25)
    ax_b.legend(
        loc="lower right", bbox_to_anchor=(0.99, 0.01), frameon=False,
        fontsize=5.65, handlelength=1.25, handletextpad=0.32, labelspacing=0.20
    )
    header(fig, ax_b, "(b)", 2.38, "Only ~3 of 6 directions pinned down")

    # ------------------------------------------------------------------
    # Panel (c): Direct Physical Plane (<n_HB>, Single-Donor %) — Explicit 4-Item Legend!
    # ------------------------------------------------------------------
    mol_nhb = pc9["mol_nhb"]
    f1_vec = pc9["f1_vec"]

    def to_phys(pi_arr):
        return pi_arr @ mol_nhb, (pi_arr @ f1_vec) * 100.0

    x_pr, y_pr = to_phys(pc9["ab_prior"])
    x_fl, y_fl = to_phys(pc9["ab_flow_J"])
    x_mc, y_mc = to_phys(pc9["ab_mcmc_J"])
    x_me, y_me = to_phys(pc9["ab_maxent_J"])
    x_A, y_A = to_phys(pc9["waterA_pi"])
    x_B, y_B = to_phys(pc9["waterB_pi"])

    _draw_smooth_lcc_contour(ax_c, x_pr, y_pr, 0.90, bw_scale=1.25, color=C_GRAY3, ls="-", lw=0.80, fill=True, alpha_fill=0.12, zorder=1)
    ax_c.scatter(x_fl[:280], y_fl[:280], s=3.2, color=C_BLUE, alpha=0.18, edgecolors="none", rasterized=True, zorder=2)
    _draw_smooth_lcc_contour(ax_c, x_fl, y_fl, 0.90, bw_scale=1.25, color=C_BLUE, ls="-", lw=1.25, fill=True, alpha_fill=0.11, zorder=4)
    _draw_smooth_lcc_contour(ax_c, x_mc, y_mc, 0.90, bw_scale=1.25, color=C_BLK, ls="--", lw=1.00, fill=False, zorder=5)

    # Both Water A and Water B are circles (black & wine); Diamond is reserved strictly for MaxEnt!
    ax_c.scatter([x_me], [y_me], s=26, marker="D", color="white", edgecolors=C_GRAY1, lw=0.95, zorder=7)
    ax_c.scatter([x_A], [y_A], s=30, marker="o", color=C_BLK, edgecolors="white", lw=0.55, zorder=8)
    ax_c.scatter([x_B], [y_B], s=30, marker="o", color=C_WINE, edgecolors="white", lw=0.55, zorder=8)

    # Clean 0.6-pt leader lines without clunky arrowheads
    ax_c.annotate(
        "Water B\n(31.4%)", xy=(x_B, y_B), xytext=(2.80, 35.5),
        fontsize=5.8, fontweight="semibold", color=C_WINE, ha="left", va="center", linespacing=1.05,
        arrowprops=dict(arrowstyle="-", color=C_WINE, lw=0.60, shrinkA=1.5, shrinkB=3.0),
    )
    ax_c.annotate(
        "Water A\n(22.6%)", xy=(x_A, y_A), xytext=(2.80, 17.0),
        fontsize=5.8, fontweight="semibold", color=C_BLK, ha="left", va="center", linespacing=1.05,
        arrowprops=dict(arrowstyle="-", color=C_BLK, lw=0.60, shrinkA=1.5, shrinkB=3.0),
    )
    ax_c.annotate(
        "MaxEnt\n(1 point)", xy=(x_me, y_me), xytext=(3.82, 24.8),
        fontsize=5.75, color=C_GRAY1, ha="left", va="center", linespacing=1.05,
        arrowprops=dict(arrowstyle="-", color=C_GRAY1, lw=0.60, shrinkA=1.5, shrinkB=3.0),
    )

    c_handles = [
        Line2D([0], [0], color=C_BLUE, lw=1.25, ls="-", label="Flow (90% CI)"),
        Line2D([0], [0], color=C_BLK, lw=1.00, ls="--", label="MCMC (90% CI)"),
        Line2D([0], [0], color=C_GRAY3, lw=0.95, ls="-", label="Prior (90% CI)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE, alpha=0.45, ms=3.5, label="Flow draws"),
    ]
    ax_c.legend(
        handles=c_handles, loc="upper right", bbox_to_anchor=(1.01, 1.01),
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.88,
        fontsize=5.65, handlelength=1.15, handletextpad=0.30, labelspacing=0.18
    )

    ax_c.set_xlim(2.74, 4.18)
    ax_c.set_xticks([2.9, 3.3, 3.7, 4.1])
    ax_c.set_ylim(2.0, 52.0)
    ax_c.set_yticks([10, 20, 30, 40, 50])
    ax_c.set_xlabel(r"Mean H-bonds / molecule $\langle n_{\mathrm{HB}}\rangle$")
    ax_c.set_ylabel("Single-donor fraction (%)")
    header(fig, ax_c, "(c)", 4.82, "Flow matches MCMC on blind ridge")

    fig.savefig(os.path.join(out_dir, "fig2_b0_benchmark.png"), dpi=300, facecolor="white", bbox_inches=None)
    fig.savefig(os.path.join(out_dir, "fig2_b0_benchmark.pdf"), facecolor="white", bbox_inches=None)
    plt.close(fig)
    print("Saved fixed-canvas Fig. 2 (`fig2_b0_benchmark.{png,pdf}`)")


def make_figB(m9: dict, pc9: dict, eig_u: dict, out_dir: str):
    W, H = 7.01, 4.56
    fig = plt.figure(figsize=(W, H), facecolor="white")

    # Spacious 2-Row Layout (Row 1 top = 4.24 in; Row 2 top = 1.98 in; headers at +5.5 pt)!
    ax_a = ax_in(fig, 0.54, 2.58, 2.30, 1.66)
    ax_chip = ax_in(fig, 3.54, 4.00, 3.35, 0.24)
    ax_bar = ax_in(fig, 3.54, 2.58, 3.35, 1.34)
    ax_c1 = ax_in(fig, 1.28, 0.42, 2.28, 1.56)
    ax_c2 = ax_in(fig, 3.80, 0.42, 2.40, 1.56)

    # ==================================================================
    # Row 1 Left — Panel (a): Slopegraph with Explicit 3-Item Legend!
    # ==================================================================
    b95 = m9["fig3a_cov_boot95"]
    nR, nJ = b95["naive_R"], b95["naive_J"]
    cR, cJ = b95["cal_R"], b95["cal_J"]

    cr_nR = m9["testB_naive_R"]["diff_cal"]["pi_crps_mean"]
    cr_nJ = m9["testB_naive_J"]["diff_cal"]["pi_crps_mean"]
    cr_cR = m9["testB_cal_R"]["diff_cal"]["pi_crps_mean"]
    cr_cJ = m9["testB_cal_J"]["diff_cal"]["pi_crps_mean"]
    pct_n = (cr_nJ - cr_nR) / cr_nR * 100.0
    pct_c = (cr_cJ - cr_cR) / cr_cR * 100.0

    ax_a.axhspan(85.0, 92.0, color="#E4F1EE", alpha=0.90, zorder=0)
    ax_a.axhline(90.0, color="#2D5A4C", ls="--", lw=0.80, zorder=1)

    xs = np.array([0.0, 1.0])
    ax_a.errorbar(
        xs, [cR[0], cJ[0]],
        yerr=[[cR[0] - cR[1], cJ[0] - cJ[1]], [cR[2] - cR[0], cJ[2] - cJ[0]]],
        fmt="s-", color=C_BLUE, lw=1.45, ms=4.4, capsize=2.2, elinewidth=0.85, zorder=5
    )
    ax_a.errorbar(
        xs, [nR[0], nJ[0]],
        yerr=[[nR[0] - nR[1], nJ[0] - nJ[1]], [nR[2] - nR[0], nJ[2] - nJ[0]]],
        fmt="o-", color=C_ORANGE, lw=1.45, ms=4.4, capsize=2.2, elinewidth=0.85, zorder=4
    )

    # Strictly outward endpoint labels (zero contact with y-spine, markers, or error bars!)
    ax_a.text(-0.08, cR[0], f"{cR[0]:.1f}%", fontsize=6.3, fontweight="bold", color=C_BLUE, ha="right", va="center")
    ax_a.text(1.08, cJ[0], f"{cJ[0]:.1f}%", fontsize=6.3, fontweight="bold", color=C_BLUE, ha="left", va="center")
    ax_a.text(-0.08, nR[0], f"{nR[0]:.1f}%", fontsize=6.3, fontweight="bold", color=C_ORANGE, ha="right", va="center")
    ax_a.text(1.08, nJ[0], f"{nJ[0]:.1f}%", fontsize=6.3, fontweight="bold", color=C_ORANGE, ha="left", va="center")

    # Explicit 3-entry legend in the wide-open lower-left region (zero floating prose between lines!)
    a3_handles = [
        Line2D([0], [0], marker="s", color=C_BLUE, lw=1.35, ms=4.0,
               label=rf"+ Discrepancy $\Sigma_\delta$ (CRPS \u2212{abs(pct_c):.0f}%, safe)"),
        Line2D([0], [0], marker="o", color=C_ORANGE, lw=1.35, ms=4.0,
               label=f"Standard naive (CRPS +{pct_n:.0f}%, worse)"),
        (Patch(facecolor="#E4F1EE", edgecolor="none"), Line2D([0], [0], color="#2D5A4C", ls="--", lw=0.8)),
    ]
    a3_labels = [
        rf"+ Discrepancy $\Sigma_\delta$ (CRPS " + f"\u2212{abs(pct_c):.0f}%, safe)",
        f"Standard naive (CRPS +{pct_n:.0f}%, worse)",
        "90% target (85\u201392% gate)",
    ]
    ax_a.legend(
        a3_handles, a3_labels, loc="lower left", bbox_to_anchor=(0.0, 0.01),
        frameon=False, fontsize=5.75, handlelength=1.35, handletextpad=0.35, labelspacing=0.25
    )

    ax_a.set_xlim(-0.56, 1.56)
    ax_a.set_ylim(58.5, 96.5)
    ax_a.set_xticks([0.0, 1.0])
    ax_a.set_xticklabels(["Raman only", "Raman + IR"])
    ax_a.set_yticks([60, 65, 70, 75, 80, 85, 90, 95])
    ax_a.set_ylabel("Truth inside 90% CI (%)")
    header(fig, ax_a, "(a)", 0.03, r"Naive IR hurts; $\Sigma_\delta$ stays safe")

    # ==================================================================
    # Row 1 Right — Panel (b): Aligned Fit Strip + Grouped Structure Bars!
    # ==================================================================
    sh = m9["env_shift_stress_test"]
    n_sh = sh["n_cases"]
    stages = [
        ("Bulk basis,\nno drift", "pure_env_shift", True),
        ("Instr. drift,\nuncorrected", "env_plus_nuisance_no_O_phi", True),
        ("+ instr.\nmodel", "env_plus_nuisance_joint_O_phi", False),
        ("+ instr.\n+ $\\Sigma_\\delta$", "env_plus_nuisance_joint_O_phi_plus_Sigma_delta", False),
    ]
    xb = np.arange(4)
    nhb_cov, nhb_lo, nhb_hi = [], [], []
    f1_cov, f1_lo, f1_hi, chi2s = [], [], [], []
    for _, k, has_sp in stages:
        dd = sh[k]
        pn = dd["cal"]["n_hb_cov90"] * 100.0
        pf = dd["cal"]["f_1don_cov90"] * 100.0
        lo_n, hi_n = _clopper_pearson_95(pn * n_sh / 100.0, n_sh)
        lo_f, hi_f = _clopper_pearson_95(pf * n_sh / 100.0, n_sh)
        nhb_cov.append(pn); nhb_lo.append(pn - lo_n); nhb_hi.append(hi_n - pn)
        f1_cov.append(pf); f1_lo.append(pf - lo_f); f1_hi.append(hi_f - pf)
        chi2s.append(dd["spec"]["posterior_predictive_chi2"] if has_sp else dd["diag"]["posterior_predictive_chi2"])

    x_lims_b = (-0.56, 4.18)
    ax_chip.axis("off")
    ax_chip.set_xlim(*x_lims_b)
    ax_chip.set_ylim(0.0, 1.0)
    ax_chip.text(
        -0.62, 0.45, "Fit $\\chi^2$\n(0.7\u20131.5)",
        ha="right", va="center", fontsize=5.8, color="#333333", linespacing=1.05, clip_on=False
    )
    for i, ch2 in enumerate(chi2s):
        passed = 0.7 <= ch2 <= 1.5
        bg = "#E6F4EA" if passed else "#FCE8E6"
        fg = "#137333" if passed else "#B3261E"
        lbl_chip = rf"{ch2:.2f} $\checkmark$" if passed else rf"{ch2:.2f} $\times$"
        pill = FancyBboxPatch(
            (xb[i] - 0.34, 0.08), 0.68, 0.78,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor=bg, edgecolor=fg, linewidth=0.65
        )
        ax_chip.add_patch(pill)
        ax_chip.text(xb[i], 0.47, lbl_chip, ha="center", va="center", fontsize=6.0, fontweight="bold", color=fg)

    header(fig, ax_chip, "(b)", 3.08, "Good fit \u2260 right H-bond structure")

    ax_bar.axhline(90.0, color="#2D5A4C", ls="--", lw=0.80, zorder=1)
    ax_bar.text(-0.50, 92.2, "90% target", fontsize=5.8, color="#2D5A4C", ha="left", va="bottom")

    bw = 0.32
    off = 0.175
    for i in range(4):
        # Left bar: H-bond count (Blue solid)
        xn = xb[i] - off
        if nhb_cov[i] > 0:
            ax_bar.bar([xn], [nhb_cov[i]], width=bw, color=C_BLUE, edgecolor=C_BLK, lw=0.55, zorder=3)
            ax_bar.errorbar([xn], [nhb_cov[i]], yerr=[[nhb_lo[i]], [nhb_hi[i]]], fmt="none", ecolor=C_BLK, elinewidth=0.75, capsize=1.8, zorder=4)
        else:
            ax_bar.errorbar([xn], [0.0], yerr=[[0.0], [nhb_hi[i]]], fmt="none", ecolor=C_BLUE, elinewidth=0.8, capsize=1.8, zorder=4)
            ax_bar.text(xn, 4.8, "0%", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=C_BLUE)

        # Right bar: Single-donor % (Wine hatched — zero zig-zag line!)
        xf = xb[i] + off
        ax_bar.bar([xf], [f1_cov[i]], width=bw, facecolor="white", edgecolor=C_WINE, hatch="///", lw=0.75, zorder=3)
        ax_bar.errorbar([xf], [f1_cov[i]], yerr=[[f1_lo[i]], [f1_hi[i]]], fmt="none", ecolor=C_BLK, elinewidth=0.75, capsize=1.8, zorder=4)

    b_handles = [
        Patch(facecolor=C_BLUE, edgecolor=C_BLK, lw=0.55, label=r"H-bond count $\langle n_{\mathrm{HB}}\rangle$"),
        Patch(facecolor="white", edgecolor=C_WINE, hatch="///", lw=0.75, label="Single-donor fraction (%)"),
    ]
    ax_bar.legend(
        handles=b_handles, loc="upper left", bbox_to_anchor=(0.0, 0.88),
        frameon=False, fontsize=5.85, handlelength=1.25, handletextpad=0.35, labelspacing=0.22
    )

    # Dedicated right lane (x = 3.42..4.15) for the M13-M18 funding-ask gap bracket!
    top4 = nhb_cov[3]
    ax_bar.plot([3.38, 3.48, 3.48, 3.38], [top4, top4, 90.0, 90.0], color=C_ORANGE, lw=0.95, zorder=5)
    ax_bar.text(
        3.53, 0.5 * (top4 + 90.0),
        "Gap to close\n(M13\u2013M18)",
        fontsize=5.8, fontweight="semibold", color=C_ORANGE, ha="left", va="center", linespacing=1.08
    )

    ax_bar.set_xlim(*x_lims_b)
    ax_bar.set_ylim(0, 102)
    ax_bar.set_yticks([0, 30, 60, 90])
    ax_bar.set_xticks(xb)
    ax_bar.set_xticklabels([s[0] for s in stages], fontsize=6.0)
    ax_bar.set_ylabel("Truth inside 90% CI (%)")

    # ==================================================================
    # Row 2 — Panel (c): Full-Width c1 (Bits) + c2 (Water A vs B) + Verdict Column!
    # ==================================================================
    eg = eig_u["eig"]
    rc = eig_u["recovery"]
    rows = [
        ("+ Standard HOD IR", eg["hod_ir"]["weak2d"], None, "hod_r_ir", C_GRAY2, False, "", "blind"),
        ("+ THz net $|n_D - n_A|$", eg["thz_abs"]["tau_0.015"]["weak2d"],
         (eg["thz_abs"]["tau_0.04"]["weak2d"], eg["thz_abs"]["tau_0.01"]["weak2d"]), "thz_abs", "#7FAFD4", False, "A", "B-blind"),
        ("+ THz imbalanced pop.", eg["thz_pop"]["tau_0.015"]["weak2d"],
         (eg["thz_pop"]["tau_0.04"]["weak2d"], eg["thz_pop"]["tau_0.01"]["weak2d"]), "thz_pop", "#7FAFD4", False, "A+B", "weak"),
        ("+ H$_2$O/D$_2$O mix (20% H)", eg["isomix_xH020"]["weak2d"], None, "isomix_xH020", C_BLUE, True, "A+B", "partial"),
        ("+ 2D-IR 2-arm corr.", eg["2dir_cov"]["tau_0.015"]["weak2d"],
         (eg["2dir_cov"]["tau_0.04"]["weak2d"], eg["2dir_cov"]["tau_0.01"]["weak2d"]), "2dir_cov", C_GREEN, True, "A+B", "resolved"),
    ]
    y_pos = np.arange(len(rows))[::-1]

    for yi, (lbl, val, wh, rkey, col, hatched, badge, _) in zip(y_pos, rows):
        disp_v = max(val, 0.025)
        ax_c1.barh(
            [yi], [disp_v], height=0.54,
            facecolor=col if not hatched else "white",
            edgecolor=col if hatched else C_BLK,
            hatch="///" if hatched else None,
            lw=0.85 if hatched else 0.55, zorder=3
        )
        if wh is not None:
            ax_c1.plot([wh[0], wh[1]], [yi, yi], color=C_BLK, lw=0.85, zorder=4)
            ax_c1.plot([wh[0], wh[0]], [yi - 0.11, yi + 0.11], color=C_BLK, lw=0.75, zorder=4)
            ax_c1.plot([wh[1], wh[1]], [yi - 0.11, yi + 0.11], color=C_BLK, lw=0.75, zorder=4)
            tx_x = max(disp_v, wh[1]) + 0.05
        else:
            tx_x = disp_v + 0.05

        if val < 0.02:
            ax_c1.text(tx_x, yi, "\u2248 0 bits", va="center", ha="left", fontsize=5.9, color="#444444")
        else:
            b_str = f" [{badge}]" if badge else ""
            ax_c1.text(tx_x, yi, f"{val:.2f}{b_str}", va="center", ha="left", fontsize=5.9,
                       fontweight="semibold" if val > 0.4 else "normal", color="#1A1A1A")

    # Neutral fill/hatch legend inside empty upper-right of c1 (rows 0..2 stop before x=0.6!)
    c1_handles = [
        Patch(facecolor="#D0D7DE", edgecolor=C_BLK, lw=0.55, label="Simulated"),
        Patch(facecolor="white", edgecolor=C_GRAY1, hatch="///", lw=0.75, label="Upper bound"),
    ]
    leg_c1 = ax_c1.legend(
        handles=c1_handles, loc="upper right", bbox_to_anchor=(0.99, 0.99),
        frameon=False, fontsize=5.85, handlelength=1.25, handletextpad=0.35, labelspacing=0.20,
        title="[A], [A+B] = modes informed", title_fontsize=5.55,
    )
    leg_c1._legend_box.align = "left"

    ax_c1.set_yticks(y_pos)
    ax_c1.set_yticklabels([r[0] for r in rows], fontsize=6.2)
    ax_c1.set_xlim(0.0, 2.25)
    ax_c1.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_c1.set_ylim(-0.55, 5.28)
    ax_c1.set_xlabel("Information on hidden modes (bits)")
    header(fig, ax_c1, "(c)", 0.03, "Which follow-on measurement breaks the 1D blind spot?")

    # --- c2: 40-Replicate Disjoint Water A (22.6%) vs Water B (31.4%) Posterior Intervals ---
    tA, tB = 22.6, 31.4
    ax_c2.plot([tA, tA], [-0.55, 4.42], color=C_BLK, ls="--", lw=0.80, zorder=1)
    ax_c2.plot([tB, tB], [-0.55, 4.42], color=C_WINE, ls="--", lw=0.80, zorder=1)

    for yi, (_, _, _, rkey, v_col, _, _, verd) in zip(y_pos, rows):
        dA = rc["WaterA"][rkey]
        dB = rc["WaterB"][rkey]
        ax_c2.plot([dA["med_q05_pct"], dA["med_q95_pct"]], [yi + 0.14, yi + 0.14], color=C_BLK, lw=1.20, zorder=3)
        ax_c2.scatter([dA["med_of_med_pct"]], [yi + 0.14], marker="o", s=16, color=C_BLK, zorder=4)
        ax_c2.plot([dB["med_q05_pct"], dB["med_q95_pct"]], [yi - 0.14, yi - 0.14], color=C_WINE, lw=1.20, zorder=3)
        ax_c2.scatter([dB["med_of_med_pct"]], [yi - 0.14], marker="o", s=16, color=C_WINE, zorder=4)

        txt_col = C_GREEN if verd == "resolved" else (C_BLUE if verd == "partial" else "#555555")
        v_wt = "bold" if verd == "resolved" else "normal"
        ax_c2.text(41.2, yi, verd, va="center", ha="left", fontsize=6.0, fontweight=v_wt, color=txt_col, clip_on=False)

    ax_c2.text(41.2, 4.65, "Verdict", va="bottom", ha="left", fontsize=6.0, fontweight="bold", color="#444444", clip_on=False)

    # Top reserved lane inside c2 (y = 4.45..5.28) holds crystal-clear 2x2 legend!
    c2_handles = [
        Line2D([0], [0], marker="o", color=C_BLK, lw=1.15, ms=3.8, label="Water A (90% CI)"),
        Line2D([0], [0], color=C_BLK, ls="--", lw=0.85, label="True A (22.6%)"),
        Line2D([0], [0], marker="o", color=C_WINE, lw=1.15, ms=3.8, label="Water B (90% CI)"),
        Line2D([0], [0], color=C_WINE, ls="--", lw=0.85, label="True B (31.4%)"),
    ]
    ax_c2.legend(
        handles=c2_handles, loc="upper center", bbox_to_anchor=(0.50, 1.03), ncol=2,
        frameon=False, fontsize=5.75, handlelength=1.25, columnspacing=1.55, handletextpad=0.35, labelspacing=0.18
    )

    ax_c2.set_yticks(y_pos)
    ax_c2.tick_params(labelleft=False)
    ax_c2.set_xlim(13.0, 40.2)
    ax_c2.set_xticks([15, 20, 25, 30, 35, 40])
    ax_c2.set_ylim(-0.55, 5.28)
    ax_c2.set_xlabel("Inferred single-donor fraction (%)")

    fig.savefig(os.path.join(out_dir, "figB_calibration_shift.png"), dpi=300, facecolor="white", bbox_inches=None)
    fig.savefig(os.path.join(out_dir, "figB_calibration_shift.pdf"), facecolor="white", bbox_inches=None)
    plt.close(fig)
    print("Saved fixed-canvas 2-row Fig. 3 (`figB_calibration_shift.{png,pdf}`)")


def main():
    # Reads metrics.json, plot_cache.npz and eig_c1_c2_unified.json from one directory (never modified)
    # and writes the figures into that directory. Default: the shipped caches next to this script.
    # Pass the rerun_outputs/ directory (filled by run_eig_and_recovery.py and run_m9_benchmark.py)
    # to draw re-run results instead.
    cache_dir = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else BENCH_DIR
    print(f"Drawing Figs. 2-3 from caches in {os.path.relpath(cache_dir)}")

    with open(os.path.join(cache_dir, "metrics.json")) as f:
        m9 = json.load(f)
    pc9 = dict(np.load(os.path.join(cache_dir, "plot_cache.npz"), allow_pickle=True))
    with open(os.path.join(cache_dir, "eig_c1_c2_unified.json")) as f:
        eig_u = json.load(f)

    make_fig2(m9, pc9, cache_dir)
    make_figB(m9, pc9, eig_u, cache_dir)


if __name__ == "__main__":
    main()
