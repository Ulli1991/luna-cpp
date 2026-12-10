"""Publication 1x4 single-row page-wide Figure 8: 3D supersonic (Mach 3.5) field-level inference on a moving 3D Voronoi mesh.

Strictly follows LUNA house style (scripts/figstyle.py + figure_critique_and_luna_style_2026-12-10.md):
- 1x4 single-row page-wide layout with explicit GridSpec dedicated colorbar columns + set_box_aspect(1.0) so ALL 4 panels
  (a), (b), (c), (d) have the EXACT SAME square axis frame width and height!
- apply_style(), decorate(ax), legend(ax) with frameon=False
- NO figure/axes titles, NO prose banner boxes, NO twinx(), NO inset_axes(), NO ax.bar()
- Bare quiet (a), (b), (c), (d) tags (fontsize=12), short 4-item legend with LUNA++ and power-of-two labels (32^3, 64^3).

Panels:
- (a) Unoptimized Mach-3.5 evolved projected column density Sigma_0 / bar{Sigma} at t_end;
- (b) Target column density Sigma^* / bar{Sigma};
- (c) Adjoint-optimized LUNA++ moving-Voronoi projected column density Sigma(t_end) / bar{Sigma} spelling "LUNA" with mid-plane Voronoi cell edges overlaid;
- (d) Column-density MSE vs Optimization iteration across LUNA++ moving (32^3, 64^3) and LUNA++ static (32^3, 64^3).

    python plot_fig8_field_inference_moving.py <primary_moving.npz> <secondary_moving.npz> <static_64.npz> <out_prefix> [static_32.npz]
"""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from scipy.spatial import Voronoi  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from figstyle import apply_style, decorate, legend  # noqa: E402


def slice_voronoi_overlay(x3d, z_mid=0.5, dz=None, pad=0.12):
    """Extract 2D planar Voronoi wireframe of 3D generators within |z - z_mid| < dz for mesh overlay."""
    if dz is None:
        n_est = round(len(x3d) ** (1.0 / 3.0))
        dz = 0.55 / max(16, n_est)
    mask = np.abs(x3d[:, 2] - z_mid) <= dz
    xy = x3d[mask, :2]
    if len(xy) < 16:
        return []
    pts_all = []
    for dx in (-1.0, 0.0, 1.0):
        for dy in (-1.0, 0.0, 1.0):
            s = xy + np.array([dx, dy])
            keep = (s[:, 0] >= -pad) & (s[:, 0] <= 1.0 + pad) & (s[:, 1] >= -pad) & (s[:, 1] <= 1.0 + pad)
            pts_all.append(s[keep])
    P = np.vstack(pts_all)
    in_box = (P[:, 0] >= -0.02) & (P[:, 0] <= 1.02) & (P[:, 1] >= -0.02) & (P[:, 1] <= 1.02)
    vor = Voronoi(P)
    polys = []
    for p_i in np.where(in_box)[0]:
        reg = vor.regions[vor.point_region[p_i]]
        if not reg or -1 in reg:
            continue
        verts = vor.vertices[reg]
        if verts.shape[0] >= 3 and np.max(np.ptp(verts, axis=0)) < 0.15:
            polys.append(verts)
    return polys


def main(argv):
    p_vis_path, p_sec_path, s64_path, out_prefix = argv[1:5]
    s32_path = argv[5] if len(argv) > 5 else None
    apply_style()

    d_vis = np.load(p_vis_path, allow_pickle=True)
    d_sec = (np.load(p_sec_path, allow_pickle=True)
             if (p_sec_path and os.path.isfile(p_sec_path) and os.path.abspath(p_sec_path) != os.path.abspath(p_vis_path))
             else None)
    ds64 = np.load(s64_path, allow_pickle=True) if (s64_path and os.path.isfile(s64_path)) else None
    ds32 = np.load(s32_path, allow_pickle=True) if (s32_path and os.path.isfile(s32_path)) else None

    col0 = d_vis["column0"]
    tgt = d_vis["target"]
    col_opt = d_vis["column"]
    x_end = d_vis["x_end"]
    dot_rel = float(d_vis["dot_rel"])
    fd1_rel = float(d_vis["fd1_rel"])

    # Explicit GridSpec with dedicated colorbar columns so ALL 4 panels (a), (b), (c), (d) have IDENTICAL square frame size!
    fig = plt.figure(figsize=(25.8, 5.3))
    gs = fig.add_gridspec(1, 9, width_ratios=[1.0, 0.042, 0.30, 1.0, 0.14, 1.0, 0.042, 0.32, 1.0], wspace=0.10)
    ax0 = fig.add_subplot(gs[0, 0])
    cax0 = fig.add_subplot(gs[0, 1])
    sp0 = fig.add_subplot(gs[0, 2])
    sp0.axis("off")
    ax1 = fig.add_subplot(gs[0, 3])
    sp_bc = fig.add_subplot(gs[0, 4])
    sp_bc.axis("off")
    ax2 = fig.add_subplot(gs[0, 5])
    cax2 = fig.add_subplot(gs[0, 6])
    sp1 = fig.add_subplot(gs[0, 7])
    sp1.axis("off")
    ax3 = fig.add_subplot(gs[0, 8])

    for ax in (ax0, ax1, ax2, ax3):
        ax.set_box_aspect(1.0)

    # --- (a) Unoptimized Mach-3.5 evolved column density at t_end ---
    v0_lo, v0_hi = float(np.percentile(col0, 1)), float(np.percentile(col0, 99))
    im0 = ax0.imshow(col0.T, origin="lower", extent=[0, 1, 0, 1], cmap="cividis",
                     vmin=v0_lo, vmax=v0_hi, aspect="auto")
    ax0.set_xlabel(r"Position $x$")
    ax0.set_ylabel(r"Position $y$")
    ax0.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    decorate(ax0)
    ax0.grid(False)
    ax0.text(0.04, 0.94, "(a)", transform=ax0.transAxes, fontsize=12, color="white", va="top", ha="left")

    # --- (b) Target column density & (c) Adjoint-optimized LUNA++ moving-Voronoi column density (shared inferno scale) ---
    vmin = float(min(tgt.min(), np.percentile(col_opt, 0.5)))
    vmax = float(max(tgt.max(), np.percentile(col_opt, 99.5)))
    ax1.imshow(tgt.T, origin="lower", extent=[0, 1, 0, 1], cmap="inferno",
               vmin=vmin, vmax=vmax, aspect="auto")
    ax1.set_xlabel(r"Position $x$")
    ax1.set_ylabel(r"Position $y$")
    ax1.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    decorate(ax1)
    ax1.grid(False)
    ax1.text(0.04, 0.94, "(b)", transform=ax1.transAxes, fontsize=12, color="white", va="top", ha="left")

    im2 = ax2.imshow(col_opt.T, origin="lower", extent=[0, 1, 0, 1], cmap="inferno",
                     vmin=vmin, vmax=vmax, aspect="auto")
    polys = slice_voronoi_overlay(x_end, z_mid=0.5)
    if polys:
        pc = PolyCollection(polys, facecolors="none", edgecolors=(0.75, 0.95, 1.0, 0.26),
                            linewidths=0.35, rasterized=True)
        ax2.add_collection(pc)
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.set_xlabel(r"Position $x$")
    ax2.set_ylabel(r"Position $y$")
    ax2.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    decorate(ax2)
    ax2.grid(False)
    ax2.text(0.04, 0.94, "(c)", transform=ax2.transAxes, fontsize=12, color="white", va="top", ha="left")

    # --- (d) Column-density MSE convergence ---
    mov_runs = [d_vis] + ([d_sec] if d_sec is not None else [])
    mov_runs.sort(key=lambda d: int(d["n"]))
    all_min, all_max = np.inf, 0.0
    for d in mov_runs:
        nd = int(d["n"])
        ls_m = "-" if nd == 32 else "--"
        col_m = "#2ca02c" if nd == 32 else "#1f77b4"
        ld = d["losses"]
        ax3.semilogy(np.arange(1, len(ld) + 1), ld, ls=ls_m, color=col_m, lw=2.0,
                     label=rf"LUNA++ moving (${nd}^3$)")
        all_min = min(all_min, float(ld.min()))
        all_max = max(all_max, float(ld.max()))
    if ds32 is not None:
        ls32 = ds32["losses"]
        ax3.semilogy(np.arange(1, len(ls32) + 1), ls32, ls="-.", color="#ff7f0e", lw=1.7,
                     label=rf"LUNA++ static (${int(ds32['n'])}^3$)")
        all_min = min(all_min, float(ls32.min()))
        all_max = max(all_max, float(ls32.max()))
    if ds64 is not None:
        ls64 = ds64["losses"]
        ax3.semilogy(np.arange(1, len(ls64) + 1), ls64, ls=":", color="#d62728", lw=1.7,
                     label=rf"LUNA++ static (${int(ds64['n'])}^3$)")
        all_min = min(all_min, float(ls64.min()))
        all_max = max(all_max, float(ls64.max()))

    ax3.set_xlabel("Optimization iteration")
    ax3.set_ylabel("Column-density MSE")
    ax3.set_ylim(0.25 * all_min, 3.0 * all_max)
    decorate(ax3)
    ax3.text(0.04, 0.08, "(d)", transform=ax3.transAxes, fontsize=12, va="bottom", ha="left")
    legend(ax3, loc="upper right", fontsize=10.8)

    # Sync colorbar bounding-box heights strictly to ax0 and ax2
    fig.canvas.draw()
    p0 = ax0.get_position()
    c0_pos = cax0.get_position()
    cax0.set_position([p0.x1 + 0.005, p0.y0, c0_pos.width, p0.height])
    cb0 = fig.colorbar(im0, cax=cax0)
    cb0.set_label(r"Initial column density $\Sigma_0 / \bar{\Sigma}$")

    p2 = ax2.get_position()
    c2_pos = cax2.get_position()
    cax2.set_position([p2.x1 + 0.005, p2.y0, c2_pos.width, p2.height])
    cb2 = fig.colorbar(im2, cax=cax2)
    cb2.set_label(r"Column density $\Sigma(t_{\rm end}) / \bar{\Sigma}$")

    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    fig.savefig(f"{out_prefix}.pdf", bbox_inches="tight")
    fig.savefig(f"{out_prefix}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    l_vis = d_vis["losses"]
    print(f"wrote {out_prefix}.pdf and {out_prefix}.png | dot={dot_rel:.2e} | fd1={fd1_rel:.2e} | "
          f"MSE_vis {l_vis[0]:.2e}->{l_vis.min():.2e} | heights={[round(ax.get_position().height, 4) for ax in (ax0, ax1, ax2, ax3)]}")


if __name__ == "__main__":
    main(sys.argv)
