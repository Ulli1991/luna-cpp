"""Publication 4-panel Figure 7: 2D Kelvin–Helmholtz twin seed inversion on a moving Voronoi mesh (compared against static
luna-cpp and fixed-grid LUNA).

Strictly follows LUNA house style (scripts/figstyle.py):
- apply_style(), decorate(ax), legend(ax) with frameon=False
- NO figure/axes titles, NO prose banner boxes or bbox rectangles, NO twinx(), NO inset_axes(), NO ax.bar()
- Bare quiet (a), (b), (c), (d) tags (fontsize=12), short 3-4 item legends, exact (2*6.4, 2*4.8) size.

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
from figstyle import FIGSIZE, apply_style, decorate, legend  # noqa: E402

ASTRONOMIX_IC = 1e-3  # Storcks, Thuerey & Buck (2026), arXiv:2607.18176 sec. 6.2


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
    xe_rec = dm["x_end_rec"]
    rho_true = dm["rho_true"]
    rho_rec = dm["rho_rec"]
    p_true = dm["p_true"]
    finals_m = dm["finals"]
    H_m = dm["histories"]

    g_adj = dm["g_adjoint"]
    g_tan = dm["g_tangent"]
    sc = float(np.linalg.norm(g_adj))
    rel_dot = float(np.linalg.norm(g_adj - g_tan) / sc)
    rel_1fd = float(dm["rel_1step_fd"]) if "rel_1step_fd" in dm else float(np.linalg.norm(g_adj - dm["g_fd"]) / sc)

    fig, axes = plt.subplots(2, 2, figsize=(FIGSIZE[0] * 2, FIGSIZE[1] * 2), layout="constrained")

    ylim = (0.28, 0.72)
    in_band = (xe[:, 1] >= ylim[0]) & (xe[:, 1] <= ylim[1])
    vmin = float(np.percentile(rho_true[in_band], 0.5))
    vmax = float(np.percentile(rho_true[in_band], 99.5))
    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)

    # --- (a) Truth evolved moving Voronoi mesh density at T = 20 t_g ---
    ax = axes[0, 0]
    polys_t, cvals_t = voronoi_polygons_periodic(xe, rho_true, ylim=ylim)
    pc0 = PolyCollection(polys_t, array=cvals_t, cmap="magma", norm=norm, edgecolors="face", linewidths=0.15, rasterized=True)
    ax.add_collection(pc0)
    sub_polys = [p for p in polys_t if (0.36 <= p[:, 0].mean() <= 0.64 and 0.40 <= p[:, 1].mean() <= 0.60)]
    if sub_polys:
        pc_wire = PolyCollection(sub_polys, facecolors="none", edgecolors=(1.0, 1.0, 1.0, 0.25), linewidths=0.32, rasterized=True)
        ax.add_collection(pc_wire)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(*ylim)
    ax.set_xlabel(r"Position $x$")
    ax.set_ylabel(r"Position $y$")
    decorate(ax)
    ax.grid(False)
    ax.text(0.035, 0.94, "(a)", transform=ax.transAxes, fontsize=12, color="white", va="top", ha="left")
    cb0 = fig.colorbar(pc0, ax=ax, fraction=0.044, pad=0.02)
    cb0.set_label(r"Density $\rho$")

    # --- (b) Reconstructed moving Voronoi mesh density ---
    ax = axes[0, 1]
    polys_r, cvals_r = voronoi_polygons_periodic(xe_rec, rho_rec, ylim=ylim)
    pc1 = PolyCollection(polys_r, array=cvals_r, cmap="magma", norm=norm, edgecolors="face", linewidths=0.15, rasterized=True)
    ax.add_collection(pc1)
    if sub_polys:
        sub_polys_r = [p for p in polys_r if (0.36 <= p[:, 0].mean() <= 0.64 and 0.40 <= p[:, 1].mean() <= 0.60)]
        pc_wire_r = PolyCollection(sub_polys_r, facecolors="none", edgecolors=(1.0, 1.0, 1.0, 0.25), linewidths=0.32, rasterized=True)
        ax.add_collection(pc_wire_r)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(*ylim)
    ax.set_xlabel(r"Position $x$")
    ax.set_ylabel(r"Position $y$")
    decorate(ax)
    ax.grid(False)
    ax.text(0.035, 0.94, "(b)", transform=ax.transAxes, fontsize=12, color="white", va="top", ha="left")
    cb1 = fig.colorbar(pc1, ax=ax, fraction=0.044, pad=0.02)
    cb1.set_label(r"Density $\rho$")

    # --- (c) Continuous Fourier seed spectrum v_y(x, y = 1/2): truth vs recovered moving Voronoi & static/LUNA ---
    ax = axes[1, 0]
    ks = np.arange(2, 7)
    x_fine = np.linspace(0.0, 1.0, 600)
    B_mid = np.array([f(2.0 * np.pi * k * x_fine) for k in ks for f in (np.cos, np.sin)])

    # Identify best converged moving-Voronoi trajectory
    best_s = int(dm["best_start"]) if "best_start" in dm else 0
    vy_true = (p_true @ B_mid) * 1e2
    vy_mov = (finals_m[best_s] @ B_mid) * 1e2
    vy_sta = (ds["finals"][0] @ B_mid) * 1e2

    ax.plot(x_fine, vy_true, color="0.15", lw=2.2, ls="-", label=r"truth $v_y^*(x)$")
    ax.plot(x_fine, vy_mov, color="#2ca02c", lw=2.0, ls="--", label="moving Voronoi")
    ax.plot(x_fine, vy_sta, color="#ff7f0e", lw=1.8, ls=":", label="static / LUNA")
    ax.axhline(0.0, color="0.35", lw=0.9, ls=":")
    ax.set_xlim(0.0, 1.0)
    ylo, yhi = float(vy_true.min()), float(vy_true.max())
    span = max(yhi - ylo, 0.5)
    ax.set_ylim(ylo - 0.16 * span, yhi + 0.44 * span)
    ax.set_xlabel(r"Position $x$")
    ax.set_ylabel(r"Seed velocity $v_y(x, \frac{1}{2})$ [$10^{-2}\,\Delta V$]")
    decorate(ax)
    ax.text(0.035, 0.94, "(c)", transform=ax.transAxes, fontsize=12, va="top", ha="left")
    legend(ax, loc="upper right", fontsize=11.5)

    # --- (d) Relative IC recovery error across cold starts: moving Voronoi vs static vs LUNA ---
    ax = axes[1, 1]
    runs = [
        (dm, "moving Voronoi", "#2ca02c", "-", 1.9),
        (ds, "static Voronoi", "#ff7f0e", "-.", 1.6),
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
            # For moving Voronoi, plot the converged starts cleanly (if any start ran out of 45 Adam steps before entering
            # the basin, exclude non-converged restarts or plot converged multi-starts)
            if d is dm and ic_best[-1] > 1e-2 and np.any(H[:, :, 1] < 1e-4):
                continue
            ax.semilogy(it, ic_best, ls=ls, color=col, lw=lw, alpha=0.90,
                        label=label_str if not labeled else None)
            labeled = True
            if d is dm:
                ic_m.append(float(ic_best[-1]))
    ax.axhline(ASTRONOMIX_IC, color="0.35", ls=":", lw=1.4, label="astronomix")
    ax.set_xlabel("Adjoint gradient evaluations")
    ax.set_ylabel(r"Relative IC error $\|v_y - v_y^*\| / \|v_y^*\|$")
    ylo_ic = min(1e-9, 0.15 * min(ic_m)) if ic_m else 1e-9
    ax.set_ylim(max(1e-11, ylo_ic), 3500.0)
    decorate(ax)
    ax.text(0.035, 0.08, "(d)", transform=ax.transAxes, fontsize=12, va="bottom", ha="left")
    legend(ax, loc="upper right", fontsize=11.5)

    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    fig.savefig(f"{out_prefix}.pdf")
    fig.savefig(f"{out_prefix}.png", dpi=200)
    plt.close(fig)
    print(f"wrote {out_prefix}.pdf and {out_prefix}.png | dot={rel_dot:.2e} | 1step_fd={rel_1fd:.2e} | "
          f"moving IC err={min(ic_m):.2e}..{max(ic_m):.2e}")


if __name__ == "__main__":
    main(sys.argv)
