"""Figures and numbers of the KH twin experiment: luna-cpp static and moving (hand-written adjoint) against LUNA (JAX).

    python kh_twin_figures.py <cpp static.npz> <cpp moving.npz> <luna.npz> <out dir>

Writes kh_twin_inverse.png (loss and IC error per gradient, with astronomix's published single-shooting IC error) and
kh_twin_density.png (the observed density at T = 20 t_g of the three runs), and prints the table rows.
"""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from figstyle import FIGSIZE, apply_style, decorate, legend  # noqa: E402

ASTRONOMIX_IC = 1e-3  # Storcks, Thuerey & Buck 2026, arXiv:2607.18176 sec. 6.2: single shooting, T = 20 t_g, Adam


def main(cs, cm, lu, out):
    apply_style()
    os.makedirs(out, exist_ok=True)
    runs = [(np.load(cs), "luna-cpp static", "C0", "-"), (np.load(cm), "luna-cpp moving", "C2", "-"),
            (np.load(lu), "LUNA (JAX)", "C1", "--")]
    for d, name, _, _ in runs:
        g, sc = d["g_adjoint"], np.linalg.norm(d["g_adjoint"])
        H = d["histories"]
        last = [h[~np.isnan(h[:, 0])][-1] for h in H]
        print(f"{name}: steps {int(d['steps'])}, dt {float(d['dt']):.4e}; |g_adj - g_tan| {np.linalg.norm(g - d['g_tangent']) / sc:.1e}, "
              f"|g_adj - g_FD| {np.linalg.norm(g - d['g_fd']) / sc:.1e}; IC error per start "
              f"{np.array2string(np.array([l[1] for l in last]), precision=1)}, gradients "
              f"{[int(np.sum(~np.isnan(h[:, 0]))) for h in H]}")
    fig, axs = plt.subplots(1, 2, figsize=(2 * FIGSIZE[0], FIGSIZE[1]))
    for d, name, col, ls in runs:
        for k, h in enumerate(d["histories"]):
            ok = ~np.isnan(h[:, 0])
            it = np.arange(1, ok.sum() + 1)
            axs[0].semilogy(it, np.minimum.accumulate(h[ok, 0]), ls, color=col, lw=1.2, label=name if k == 0 else None)
            axs[1].semilogy(it, h[ok, 1], ls, color=col, lw=1.2, label=name if k == 0 else None)
    axs[1].axhline(ASTRONOMIX_IC, color="k", ls=":", label="astronomix, published (Adam)")
    axs[0].set_ylabel(r"loss $L$ (best so far)")
    axs[1].set_ylabel(r"IC error $\|v_y - v_y^*\| / \|v_y^*\|$")
    for a in axs:
        a.set_xlabel("gradient evaluations (L-BFGS-B)")
        decorate(a)
        legend(a, fontsize=11)
    fig.savefig(f"{out}/kh_twin_inverse.png")
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(3 * FIGSIZE[0] * 0.75, FIGSIZE[1] * 0.85))
    s, m, l = runs[0][0], runs[1][0], runs[2][0]
    n = int(s["n"])
    vmin, vmax = np.percentile(l["rho_true"], [1, 99])
    axs[0].imshow(s["rho_true"].reshape(n, n).T, origin="lower", extent=[0, 1, 0, 1], cmap="viridis", vmin=vmin, vmax=vmax)
    axs[0].text(0.03, 0.92, "luna-cpp static", transform=axs[0].transAxes, fontsize=11, bbox=dict(fc="w", ec="none", alpha=0.8))
    xe = m["x_end"]
    axs[1].scatter(xe[:, 0], xe[:, 1], c=m["rho_true"], s=0.3, cmap="viridis", vmin=vmin, vmax=vmax, linewidths=0)
    axs[1].text(0.03, 0.92, "luna-cpp moving (cells)", transform=axs[1].transAxes, fontsize=11, bbox=dict(fc="w", ec="none", alpha=0.8))
    im = axs[2].imshow(l["rho_true"].T, origin="lower", extent=[0, 1, 0, 1], cmap="viridis", vmin=vmin, vmax=vmax)
    axs[2].text(0.03, 0.92, "LUNA", transform=axs[2].transAxes, fontsize=11, bbox=dict(fc="w", ec="none", alpha=0.8))
    for a in axs:
        a.set_xlim(0, 1)
        a.set_ylim(0.3, 0.7)
        a.set_aspect("equal")
        a.set_xlabel(r"$x$")
        a.grid(False)
    axs[0].set_ylabel(r"$y$")
    fig.colorbar(im, ax=axs, label=r"$\rho$ at $T = 20\,t_g$", shrink=0.8)
    fig.savefig(f"{out}/kh_twin_density.png")
    plt.close(fig)
    for d, name, _, _ in runs:
        print(f"{name}: ms forward {float(d['ms_forward']):.0f}, "
              + (f"adjoint {float(d['ms_adjoint']):.0f}, one tangent {float(d['ms_tangent']):.0f}" if "ms_adjoint" in d else
                 f"value_and_grad {float(d['ms_grad']):.0f}, jacfwd (10) {float(d['ms_jacfwd']):.0f}")
              + f"; peak {int(d['peak_bytes']) / 2**20:.0f} MiB ({int(d['peak_bytes']) / int(d['n'])**2:.0f} B/cell); "
              f"inversion {float(d['inversion_wall_s']):.0f} s")


if __name__ == "__main__":
    main(*sys.argv[1:5])
