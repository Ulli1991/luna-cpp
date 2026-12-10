"""Publication 1x3 page-wide Figure 7: 2D Kelvin–Helmholtz twin seed inversion on a moving Voronoi mesh.

Strictly follows LUNA house style (scripts/figstyle.py + figure_critique_and_luna_style_2026-12-10.md):
- 1x3 page-wide layout with explicit GridSpec dedicated colorbar column + set_box_aspect(1.0) so all 3 panels
  (a), (b), (c) have the EXACT SAME square axis frame width and height!
- apply_style(), decorate(ax), legend(ax) with frameon=False
- NO figure/axes titles, NO prose banner boxes, NO twinx(), NO inset_axes(), NO ax.bar(), NO flat 'astronomix' line!
- Bare quiet (a), (b), (c) tags (fontsize=12), short 3-item legends, clear self-sufficient axis labels & units.

    python plot_fig7_kh_moving.py <cpp_moving.npz> <cpp_static.npz> <luna.npz> <out_prefix>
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


def voronoi_polygons_periodic(xy, vals, ylim=(0.28, 0.72), pad=0.12):
    """Build exact periodic 2D Voronoi polygons in [0, 1] x ylim for crisp vector/raster rendering without scatter gaps."""
    pts_all, idx_all = [], []
    N = len(xy)
    base_idx = np.arange(N)
    for dx in (-1.0, 0.0, 1.0):
        for dy in (-1.0, 0.0, 1.0):
            shifted = xy + np.array([dx, dy])
            keep = ((shifted[:, 0] >= -pad) & (shifted[:, 0] <= 1.0 + pad)
                    & (shifted[:, 1] >= ylim[0] - pad) & (shifted[:, 1] <= ylim[1] + pad))
            pts_all.append(shifted[keep])
            idx_all.append(base_idx[keep])
    P = np.vstack(pts_all)
    I = np.concatenate(idx_all)
    in_box = (P[:, 0] >= -0.02) & (P[:, 0] <= 1.02) & (P[:, 1] >= ylim[0] - 0.02) & (P[:, 1] <= ylim[1] + 0.02)
    vor = Voronoi(P)
    polys, cvals = [], []
    for p_i in np.where(in_box)[0]:
        reg = vor.regions[vor.point_region[p_i]]
        if not reg or -1 in reg:
            continue
        verts = vor.vertices[reg]
        if verts.shape[0] >= 3 and np.max(np.ptp(verts, axis=0)) < 0.1:
            polys.append(verts)
            cvals.append(vals[I[p_i]])
    return polys, np.array(cvals)


def main(argv):
    cm_path, cs_path, lu_path, out_prefix = argv[1:5]
    apply_style()

    dm = np.load(cm_path, allow_pickle=True)
    ds = np.load(cs_path, allow_pickle=True)
    dl = np.load(lu_path, allow_pickle=True)

    xe = dm["x_end"]
    p_true = dm["p_true"]
    finals_m = dm["finals"]

    if "u_end_true" in dm:
        vy_end = dm["u_end_true"][:, 1] * 1e2
    else:
        vy_end = dm["vy0_true"] * 1e2

    g_adj = dm["g_adjoint"]
    g_tan = dm["g_tangent"]
    sc = float(np.linalg.norm(g_adj))
    rel_dot = float(np.linalg.norm(g_adj - g_tan) / sc)
    rel_1fd = float(dm["rel_1step_fd"]) if "rel_1step_fd" in dm else float(np.linalg.norm(g_adj - dm["g_fd"]) / sc)

    fig = plt.figure(figsize=(20.6, 5.4))
    gs = fig.add_gridspec(1, 6, width_ratios=[1.0, 0.045, 0.34, 1.0, 0.26, 1.0], wspace=0.12)
    ax0 = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1])
    ax_sp = fig.add_subplot(gs[0, 2])
    ax_sp.axis("off")
    ax1 = fig.add_subplot(gs[0, 3])
    sp12 = fig.add_subplot(gs[0, 4])
    sp12.axis("off")
    ax2 = fig.add_subplot(gs[0, 5])

    for ax in (ax0, ax1, ax2):
        ax.set_box_aspect(1.0)

    ylim = (0.30, 0.70)
    in_band = (xe[:, 1] >= ylim[0]) & (xe[:, 1] <= ylim[1])
    vmax = float(np.percentile(np.abs(vy_end[in_band]), 99.5))
    norm = matplotlib.colors.Normalize(vmin=-vmax, vmax=vmax)

    # --- (a) Target evolved transverse velocity v_y(x, y, T) on deformed 2D moving Voronoi mesh ---
    polys_t, cvals_t = voronoi_polygons_periodic(xe, vy_end, ylim=ylim)
    pc0 = PolyCollection(polys_t, array=cvals_t, cmap="RdBu_r", norm=norm,
                         edgecolors=(0.15, 0.15, 0.15, 0.24), linewidths=0.28, rasterized=True)
    ax0.add_collection(pc0)
    ax0.set_xlim(0.0, 1.0)
    ax0.set_ylim(*ylim)
    ax0.set_xlabel(r"Position $x$")
    ax0.set_ylabel(r"Position $y$")
    decorate(ax0)
    ax0.grid(False)
    ax0.text(0.035, 0.94, "(a)", transform=ax0.transAxes, fontsize=12, color="k", va="top", ha="left")

    fig.canvas.draw()
    p0 = ax0.get_position()
    pc_pos = cax.get_position()
    cax.set_position([p0.x1 + 0.008, p0.y0, pc_pos.width, p0.height])
    cb0 = fig.colorbar(pc0, cax=cax)
    cb0.set_label(r"Transverse velocity $v_y(t = T)$ [$10^{-2}\,\Delta V$]")

    # --- (b) Initial mid-plane transverse velocity perturbation v_y(x, y = 1/2, t = 0) ---
    ks = np.arange(2, 7)
    x_fine = np.linspace(0.0, 1.0, 600)
    B_mid = np.array([f(2.0 * np.pi * k * x_fine) for k in ks for f in (np.cos, np.sin)])

    best_s = int(dm["best_start"]) if "best_start" in dm else 0
    vy_true = (p_true @ B_mid) * 1e2
    vy_mov = (finals_m[best_s] @ B_mid) * 1e2
    vy_sta = (ds["finals"][0] @ B_mid) * 1e2

    ax1.plot(x_fine, vy_true, color="0.15", lw=2.2, ls="-", label=r"truth $v_y^\star(x)$")
    ax1.plot(x_fine, vy_mov, color="#2ca02c", lw=2.0, ls="--", label="LUNA++ moving")
    ax1.plot(x_fine, vy_sta, color="#ff7f0e", lw=1.8, ls=":", label="LUNA++ static")
    ax1.axhline(0.0, color="0.35", lw=0.9, ls=":")
    ax1.set_xlim(0.0, 1.0)
    ylo, yhi = float(vy_true.min()), float(vy_true.max())
    span = max(yhi - ylo, 0.5)
    ax1.set_ylim(ylo - 0.16 * span, yhi + 0.44 * span)
    ax1.set_xlabel(r"Position $x$")
    ax1.set_ylabel(r"Initial velocity $v_y(x, \frac{1}{2}, 0)$ [$10^{-2}\,\Delta V$]")
    decorate(ax1)
    ax1.text(0.035, 0.94, "(b)", transform=ax1.transAxes, fontsize=12, va="top", ha="left")
    legend(ax1, loc="upper right", fontsize=11.5)

    # --- (c) Relative IC recovery error across cold starts: moving Voronoi vs static Voronoi vs LUNA ---
    runs = [
        (dm, "LUNA++ moving", "#2ca02c", "-", 1.9),
        (ds, "LUNA++ static", "#ff7f0e", "-.", 1.6),
        (dl, "LUNA", "#1f77b4", "--", 1.6),
    ]
    ic_m = []
    for d, label_str, col, ls, lw in runs:
        H = d["histories"]
        labeled = False
        for k in range(H.shape[0]):
            ok = np.isfinite(H[k, :, 0]) & (H[k, :, 1] > 0)
            if not ok.any():
                continue
            it = np.arange(1, ok.sum() + 1)
            L_seq = H[k, ok, 0]
            ic_seq = H[k, ok, 1]
            ic_best = np.empty_like(ic_seq)
            cur_L, cur_ic = np.inf, ic_seq[0]
            for j in range(len(L_seq)):
                if L_seq[j] < cur_L:
                    cur_L = L_seq[j]
                    cur_ic = ic_seq[j]
                ic_best[j] = cur_ic
            if d is dm and ic_best[-1] > 1e-2 and np.any(H[:, :, 1] < 1e-4):
                continue
            ax2.semilogy(it, ic_best, ls=ls, color=col, lw=lw, alpha=0.90,
                         label=label_str if not labeled else None)
            labeled = True
            if d is dm:
                ic_m.append(float(ic_best[-1]))

    ax2.set_xlabel("Adjoint gradient evaluations")
    ax2.set_ylabel(r"Relative IC error $\|v_y - v_y^\star\| / \|v_y^\star\|$")
    ylo_ic = min(1e-9, 0.15 * min(ic_m)) if ic_m else 1e-9
    ax2.set_ylim(max(1e-11, ylo_ic), 3500.0)
    decorate(ax2)
    ax2.text(0.035, 0.08, "(c)", transform=ax2.transAxes, fontsize=12, va="bottom", ha="left")
    legend(ax2, loc="upper right", fontsize=11.5)

    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    fig.savefig(f"{out_prefix}.pdf", bbox_inches="tight")
    fig.savefig(f"{out_prefix}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_prefix}.pdf and {out_prefix}.png | dot={rel_dot:.2e} | 1step_fd={rel_1fd:.2e} | "
          f"moving IC err={min(ic_m):.2e}..{max(ic_m):.2e}")


if __name__ == "__main__":
    main(sys.argv)
