#!/usr/bin/env python3
"""
make_fig_3d.py (v5 — Nature/Science Production Layout on Fixed 7.01 x 4.78 in Canvas):
Usage: python3 cluster3d/make_fig_3d.py [CACHE_DIR]
  Reads metrics_3d.json and eval_samples.npz from CACHE_DIR (default: the shipped files next to this
  script; pass cluster3d/rerun_outputs after re-training) and writes the figure into CACHE_DIR.
  The rendered shell images always come from the shipped pov_shells/.
- Exact fixed physical-inch `ax_in` placement (`savefig(..., bbox_inches=None)`).
- Compact single-row top frequency ticks on (a) so `(a)`, `(b)`, `(c)` headers sit tightly
  anchored at `top spine + 11 pt` with zero floating void!
- Wine `#8E2C5E` Partner H-bond in (d) so blue `#0072B2` means strictly `free OH` / `3D Flow`,
  linked dark-grey shape glyphs (`● d1`, `■ d2`, `▲ d3`), horizontal category labels in (c),
  and complete bottom key strip.
"""
import json
import os
import sys
import warnings
import numpy as np
warnings.filterwarnings("ignore", category=RuntimeWarning)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory, offset_copy
from scipy.stats import gaussian_kde

from cluster_physics import omega10_from_E

CLUSTER_DIR = os.path.dirname(os.path.abspath(__file__))
POV_DIR = os.path.join(CLUSTER_DIR, "pov_shells")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "mathtext.default": "regular",
    "font.size": 7.0,
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.3,
    "ytick.labelsize": 6.3,
    "legend.fontsize": 6.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#1A1A1A",
    "axes.linewidth": 0.65,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.pad": 2.0,
    "ytick.major.pad": 2.0,
    "axes.labelpad": 2.8,
    "axes.unicode_minus": True,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLK = "#1A1A1A"
C_MD = "#2C3238"
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_WINE = "#8E2C5E"
C_GRY = "#646D76"
C_LGRY = "#C9D1D9"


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


def _draw_pov_shell(ax, shell_name: str, pov_meta: dict, meta: dict, sub_tag: str, mk_sym: str, box_w: float, box_h: float):
    ax.set_facecolor("white")
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(C_LGRY)
        sp.set_linewidth(0.65)
    ax.set_xticks([])
    ax.set_yticks([])

    png_p = pov_meta["png"] if os.path.isabs(pov_meta["png"]) else os.path.join(CLUSTER_DIR, pov_meta["png"])
    img = mpimg.imread(png_p)
    img_h, img_w = img.shape[:2]
    img_aspect = img_w / img_h
    ax_phys_aspect = box_w / box_h

    avail_x = 0.94 if shell_name == "DDAA" else 0.97
    avail_y = 0.77 if shell_name == "DDAA" else 0.82
    if (avail_x * ax_phys_aspect) / avail_y >= img_aspect:
        dy = avail_y
        dx = dy * img_aspect / ax_phys_aspect
    else:
        dx = avail_x
        dy = dx * ax_phys_aspect / img_aspect

    x0 = 0.5 - 0.5 * dx
    x1 = 0.5 + 0.5 * dx
    y_center = 0.485 if shell_name == "DDAA" else 0.505
    y0 = y_center - 0.5 * dy
    y1 = y_center + 0.5 * dy
    ax.imshow(img, extent=[x0, x1, y0, y1], aspect="auto", interpolation="lanczos", zorder=1)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)

    if meta["other_don"] == 0:
        hu, hv = pov_meta["H_partner_uv"]
        hx = x0 + hu * (x1 - x0)
        hy = y0 + hv * (y1 - y0)
        tx, ty = (hx - 0.19, hy + 0.14) if shell_name == "DAA-don" else (hx - 0.13, hy + 0.16)
        ax.annotate(
            "free OH", xy=(hx, hy), xytext=(tx, ty),
            fontsize=6.2, fontstyle="italic", fontweight="semibold", color=C_BLUE,
            ha="center", va="bottom",
            arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=0.80, mutation_scale=6.0, shrinkA=1.0, shrinkB=4.5),
            zorder=8,
        )

    partner_str = "donating" if meta["other_don"] == 1 else "dangling"
    ax.scatter([0.055], [0.938], marker=mk_sym, s=22, color="#3A4046", edgecolor="white", linewidth=0.45, transform=ax.transAxes, zorder=10)
    ax.text(0.095, 0.96, sub_tag, transform=ax.transAxes, ha="left", va="top",
            fontsize=6.9, fontweight="bold", color=C_BLK, zorder=10)
    ax.text(0.96, 0.96, rf"$E_{{\mathrm{{loc}}}}={meta['E_loc_au']:.4f}$ a.u.", transform=ax.transAxes,
            ha="right", va="top", fontsize=6.2, color="#444444", zorder=10)
    ax.text(0.50, 0.03, rf"$q_{{\mathrm{{tet}}}}={meta['q_tet']:.2f}$, $n_{{\mathrm{{HB}}}}={meta['n_hb']}$, partner: {partner_str}",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=6.3, color=C_BLK, zorder=10)


def make_figC(cache_dir: str = CLUSTER_DIR):
    with open(os.path.join(cache_dir, "metrics_3d.json")) as f:
        M = json.load(f)
    D = np.load(os.path.join(cache_dir, "eval_samples.npz"))

    W, H = 7.01, 4.78
    fig = plt.figure(figsize=(W, H), facecolor="white")

    # Top Row (y0 = 3.04, h = 1.38 -> top = 4.42 in; unified header baseline at spine + 11.5 pt = 4.58 in)
    ax_a = ax_in(fig, 0.52, 3.04, 1.72, 1.38)
    ax_b = ax_in(fig, 2.82, 3.04, 1.76, 1.38)
    ax_c = ax_in(fig, 5.14, 3.04, 1.78, 1.38)

    # Bottom Row (3 boxes: y0 = 0.36, h = 2.04 -> top = 2.40 in; (d) header at spine + 5.5 pt)
    bw_d, bh_d, y0_d = 2.18, 2.04, 0.36
    ax_d = [
        ax_in(fig, 0.14, y0_d, bw_d, bh_d),
        ax_in(fig, 2.44, y0_d, bw_d, bh_d),
        ax_in(fig, 4.74, y0_d, bw_d, bh_d),
    ]

    # =========================================================================
    # Panel (a): Recomputed E_loc vs Target E_loc (Compact 1-Row Top Ticks!)
    # =========================================================================
    E_tgt = D["eval_E_target"].astype(np.float64)
    E_gen = D["eval_E_gen"].astype(np.float64)
    fid = M["metric1_condition_fidelity"]

    ax_a.axvspan(0.030, 0.040, color="#EAEFF5", alpha=0.95, zorder=0)
    ax_a.text(0.035, 0.064, "slice \u2192 b,c", fontsize=5.4, color="#4A5568", ha="center", va="top", zorder=5)
    hb = ax_a.hexbin(
        E_tgt, E_gen, gridsize=34, cmap="Blues", mincnt=1,
        extent=[-0.005, 0.068, -0.005, 0.068], linewidths=0.10, zorder=2
    )
    hb.set_clip_on(True)
    cax = ax_a.inset_axes([0.07, 0.82, 0.32, 0.045])
    cb = fig.colorbar(hb, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=5.4, length=1.5, pad=1.0, direction="out")
    cb.outline.set_linewidth(0.45)
    cax.set_title("Count / bin", fontsize=5.5, pad=1.5, color="#333333")

    ax_a.plot([-0.005, 0.068], [-0.005, 0.068], color=C_BLK, ls="--", lw=0.90, zorder=3)
    ax_a.set_xlim(-0.005, 0.068)
    ax_a.set_ylim(-0.005, 0.068)
    ax_a.set_xticks([0.00, 0.02, 0.04, 0.06])
    ax_a.set_yticks([0.00, 0.02, 0.04, 0.06])
    ax_a.set_xlabel(r"Target $E_{\mathrm{loc}}$ (a.u.)")
    ax_a.set_ylabel(r"Recomputed $E_{\mathrm{loc}}^{\mathrm{gen}}$ (a.u.)")

    # Compact single-row top frequency ticks (no 2nd title row pushing headers into the sky!)
    ax_a_top = ax_a.twiny()
    ax_a_top.set_xlim(ax_a.get_xlim())
    e_ticks = [0.00, 0.02, 0.04, 0.06]
    top_lbls = [f"{omega10_from_E(e):.0f}" for e in e_ticks]
    top_lbls[-1] = top_lbls[-1] + r" cm$^{-1}$"
    ax_a_top.set_xticks(e_ticks)
    ax_a_top.set_xticklabels(top_lbls, fontsize=5.7, color=C_GRY)
    ax_a_top.spines["right"].set_visible(False)
    ax_a_top.spines["top"].set_color("#999999")
    ax_a_top.spines["top"].set_linewidth(0.55)
    ax_a_top.tick_params(direction="out", length=2.0, width=0.55, pad=1.0, colors=C_GRY)

    ax_a.text(
        0.97, 0.05,
        rf"$R^2 = {fid['r2']:.3f}$" + "\n" + rf"$\mathrm{{MAE}} = {fid['mae_au']:.4f}$ a.u.",
        transform=ax_a.transAxes, ha="right", va="bottom", fontsize=6.2, color=C_BLK, linespacing=1.20
    )
    header(fig, ax_a, "(a)", 0.03, "Local field fidelity", pad_pt=11.5)

    # =========================================================================
    # Panel (b): Fixed-E_loc q_tet Distribution (Dark-Grey Shape Markers Linked to d1-d3!)
    # =========================================================================
    b0 = M["metric4_fixed_E_invariant_observables"]["[0.030, 0.040]"]
    q_gen = D["bin0_gen_q_tet"].astype(np.float64)
    q_md = D["bin0_md_q_tet"].astype(np.float64)

    q_grid = np.linspace(-0.12, 1.0, 260)
    pdf_md = 2.0 * gaussian_kde(np.concatenate([q_md, 2.0 - q_md]), bw_method="scott")(q_grid)
    pdf_gen = 2.0 * gaussian_kde(np.concatenate([q_gen, 2.0 - q_gen]), bw_method="scott")(q_grid)

    ax_b.fill_between(q_grid, 0.0, pdf_gen, color=C_BLUE, alpha=0.14, lw=0, zorder=1)
    ax_b.plot(q_grid, pdf_md, color=C_MD, lw=1.35, label="Held-out MD", zorder=3)
    ax_b.plot(q_grid, pdf_gen, color=C_BLUE, lw=1.35, ls="--", label="3D Flow", zorder=4)

    sh_meta = M["showcase_degenerate_clusters"]
    sh_markers = ["o", "s", "^"]
    sh_labels = ["d1", "d2", "d3"]
    for k_i, sm in enumerate(sh_meta):
        qv = float(sm["q_tet"])
        ax_b.plot([qv, qv], [0.0, 0.16], color="#3A4046", lw=0.75, zorder=5)
        ax_b.scatter([qv], [0.16], marker=sh_markers[k_i], s=20, color="#3A4046", edgecolor="white", linewidth=0.5, clip_on=False, zorder=6)
        tx = qv - 0.04 if k_i == 0 else qv
        ha_m = "right" if k_i == 0 else "center"
        ax_b.text(tx, 0.25, sh_labels[k_i], ha=ha_m, va="bottom", fontsize=6.0, fontweight="bold", color="#222222", zorder=7)

    ax_b.set_xlim(-0.15, 1.04)
    ax_b.set_ylim(-0.08, max(pdf_md.max(), pdf_gen.max()) * 1.28)
    ax_b.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_b.set_xlabel(r"Tetrahedral order $q_{\mathrm{tet}}$")
    ax_b.set_ylabel("Probability density")

    ax_b.legend(loc="upper left", bbox_to_anchor=(0.0, 1.00), frameon=False, handlelength=1.4, handletextpad=0.35, labelspacing=0.22)
    ax_b.text(0.03, 0.72, "Under-tetrahedral\nbias (fix: M1\u2013M6)", transform=ax_b.transAxes,
              ha="left", va="top", fontsize=5.85, color="#444444", linespacing=1.15)
    header(fig, ax_b, "(b)", 2.38, "Tetrahedral order in slice", pad_pt=11.5)

    # =========================================================================
    # Panel (c): Sub-Motif Shares at Fixed Field (Horizontal Labels — Zero Droop!)
    # =========================================================================
    md_p = b0["motif_distribution"]["md_probs"]
    gen_p = b0["motif_distribution"]["gen_probs"]
    labels_bar = ["DDAA", "DDA", "DAA", "DA", "DDAAA", "Free"]
    vals_md = [md_p["DDAA"], md_p["DDA"], md_p["DAA-don"], md_p["DA-don"], md_p["DDAAA"], md_p["Free-AA"] + md_p["Free-lowA"]]
    vals_gen = [gen_p["DDAA"], gen_p["DDA"], gen_p["DAA-don"], gen_p["DA-don"], gen_p["DDAAA"], gen_p["Free-AA"] + gen_p["Free-lowA"]]

    x_pos = np.arange(len(labels_bar))
    w = 0.36
    ax_c.bar(x_pos - w / 2, vals_md, width=w, color=C_MD, alpha=0.90, edgecolor=C_BLK, lw=0.5, label="Held-out MD")
    ax_c.bar(x_pos + w / 2, vals_gen, width=w, color=C_BLUE, alpha=0.92, edgecolor="#004B75", lw=0.5, label="3D Flow")
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels(labels_bar, fontsize=5.85)
    ax_c.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax_c.set_xlabel("Sub-motif (donor arm; Free = pooled)")
    ax_c.set_ylabel("Sub-motif share")
    ax_c.set_ylim(0, 0.67)

    tvd = b0["motif_distribution"]["tvd"]
    ax_c.legend(loc="upper right", bbox_to_anchor=(1.00, 1.00), frameon=False, handlelength=1.2, handletextpad=0.35, labelspacing=0.22)
    ax_c.text(
        0.98, 0.72,
        f"Gap: {tvd:.2f} (target \u2264 0.05)\n3421\u20133532 " + r"cm$^{-1}$",
        transform=ax_c.transAxes, ha="right", va="top", fontsize=5.8, color="#333333", linespacing=1.18
    )
    header(fig, ax_c, "(c)", 4.74, "Sub-motifs at fixed field", pad_pt=11.5)

    # =========================================================================
    # Panel (d): Three Distinct Generated Local Solvation Shells at 3448 cm^-1
    # =========================================================================
    with open(os.path.join(POV_DIR, "shells_meta.json")) as f:
        pov_meta_all = json.load(f)

    shell_names = ["DDAA", "DAA-don", "DA-don"]
    sub_tags = ["(d1) DDAA-don", "(d2) DAA-don", "(d3) DA-don"]
    for i in range(3):
        _draw_pov_shell(ax_d[i], shell_names[i], pov_meta_all[shell_names[i]], sh_meta[i], sub_tags[i], sh_markers[i], bw_d, bh_d)

    header(fig, ax_d[0], "(d)", 0.03, r"Same frequency (3448 cm$\mathbf{^{-1}}$), three different 3D H-bond shells", pad_pt=5.5)

    # Complete, uniform bottom key strip with generous spacing (columnspacing=1.08, handletextpad=0.45)!
    hb_ls = (0, (1.2, 1.5))
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#991B1B", markeredgecolor="#6E1111", ms=5.2, label="Central O"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#DC4C3E", markeredgecolor="#A63226", ms=4.8, label="H-bonded O"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#EAEFF5", markeredgecolor="#5A6675", ms=4.0, label="H atom"),
        Line2D([0], [0], color="#E07A00", lw=2.0, ls="-", label="Probe O\u2013H"),
        Line2D([0], [0], color=C_ORANGE, lw=1.5, ls=hb_ls, label="Probe H-bond"),
        Line2D([0], [0], color=C_WINE, lw=1.5, ls=hb_ls, label="Partner H-bond"),
        Line2D([0], [0], color="#2F3640", lw=1.4, ls=hb_ls, label="Accepted H-bond"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#94A3B8", markeredgecolor="#94A3B8", alpha=0.35, ms=4.6, label="Spectator"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", bbox_to_anchor=(0.50, 0.008),
        ncol=8, frameon=False, fontsize=5.8, handlelength=1.35, columnspacing=1.18, handletextpad=0.52
    )

    fig.savefig(os.path.join(cache_dir, "figC_3d_equivariant.png"), dpi=300, facecolor="white", bbox_inches=None)
    fig.savefig(os.path.join(cache_dir, "figC_3d_equivariant.pdf"), facecolor="white", bbox_inches=None)
    plt.close(fig)
    print(f"Saved fixed-canvas Fig. 4 (`figC_3d_equivariant.{{png,pdf}}`) in {os.path.relpath(cache_dir)}")


if __name__ == "__main__":
    make_figC(os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else CLUSTER_DIR)
