"""Generate Figures 1 to 6 of the luna-cpp short paper into code_paper_figs/.

Follows LUNA house style (scripts/figstyle.py):
- apply_style(), decorate(ax), legend(ax) with frameon=False
- NO ax.set_title / fig.suptitle / prose banner boxes
- Bare quiet (a), (b), (c), (d) tags (fontsize=12, no bbox) where multi-panel
- NO twinx() dual y-axes, NO inset_axes(), Unicode en-dashes (–)
- Exact (N_col * 6.4, N_row * 4.8) dimensions (or standard LUNA aspect)

Usage:
    /u/uli/jax-env/bin/python scripts/make_code_paper_figs.py [1 2 3 4 5 6]
"""
import csv
import glob
import hashlib
import json
import os
import re
import statistics
import sys
from collections import defaultdict

import h5py
import matplotlib
import matplotlib.colors
import matplotlib.ticker
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from scipy.spatial import Voronoi, cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from figstyle import FIGSIZE, apply_style, decorate, legend  # noqa: E402
import ladder_1d as lad  # noqa: E402
import problems_1d as pr1d  # noqa: E402
from luna.hydro import exact_sedov  # noqa: E402

OUT = os.path.join(REPO, "code_paper_figs")
VOR_RUNS = "/raven/u/uli/voronoi-cpp"
REFS = "/raven/u/uli/luna-reference-solutions"
LAD_RUNS = f"{VOR_RUNS}/build-1dtests/runs"
LADDER_JSON = f"{VOR_RUNS}/build-1dtests/report/ladder_1d.json"
CODES_ROWS = "/ptmp/uli/luna-cpp-codes-suite/runs/1d/rows"
VORTEX_LOGS = f"{VOR_RUNS}/build-1ddiag/logs"
VORTEX_ONEPASS = os.path.join(REPO, "docs", "data", "vortex_3d_onepass_33640877.txt")
KH_TABLE = f"{VOR_RUNS}/build-2d/runs/kh_table.md"
KH_FIELDS = f"{VOR_RUNS}/build-2d/runs"
DIMS_LOGS = f"{VOR_RUNS}/build-roofline/logs"
SCAN_1GPU = os.path.join(REPO, "docs", "data", "scan_1gpu_33661851.csv")

SEDOV_P1_256 = "/ptmp/uli/ale-opt/ver-33663847/sedov_256_p1"
SEDOV_P2_256 = "/ptmp/uli/ale-verify/acc-33628077/sedov_256_p2"
SEDOV_STA_256 = "/ptmp/uli/voronoi-cpp-builds/build-limiters/sedov/static_face_256"
SEDOV_LUNA_256 = "/ptmp/uli/voronoi-cpp-builds/build-limiters/sedov/luna/luna1_256.npz"

# LUNA tab palette
C_BLUE = "#1f77b4"    # LUNA
C_ORANGE = "#ff7f0e"  # luna-cpp static / 2-pass
C_RED = "#d62728"     # AREPO / fixed-grid
C_GREEN = "#2ca02c"   # luna-cpp moving / 1-pass ALE
C_PURPLE = "#9467bd"  # GIZMO MFM
C_BROWN = "#8c564b"   # GIZMO MFV
C_GRAY = "0.35"

KPC, MSUN, YEAR, PC, MP = 3.08568e21, 1.98892e33, 3.15576e7, 3.08568e18, 1.67262e-24
UNIT_T = KPC / 1e5
UNIT_RHO = 1e10 * MSUN / KPC ** 3
UNIT_P = 1e10 * MSUN / (KPC * (KPC / 1e5) ** 2)
BOX_SEDOV = 0.05  # kpc


def save_both(fig, slug):
    os.makedirs(OUT, exist_ok=True)
    pdf = os.path.join(OUT, f"{slug}.pdf")
    png = os.path.join(OUT, f"{slug}.png")
    fig.savefig(pdf)
    fig.savefig(png, dpi=200)
    plt.close(fig)
    print(f"wrote {pdf} and {png}")


def tag(ax, label, x=0.035, y=0.94, color="k", ha="left", va="top"):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=12, color=color, ha=ha, va=va)


def load_1d_run(root, series, problem, n):
    ext = ".npz" if series.startswith("luna") else ".npy"
    path = f"{root}/{series}_{problem}_{n}{ext}"
    a, b, W = lad.cells(path, problem)
    return 0.5 * (a + b), W[0], W[1], W[2]


def reference_file(rel):
    for root in (REFS, "/raven/u/uli/lrs-fixed-grid"):
        full = f"{root}/{rel}"
        if not os.path.isfile(full):
            continue
        manifest = json.load(open(f"{root}/MANIFEST.json"))
        files = manifest if isinstance(manifest, list) else manifest.get("files", manifest)
        want = {f["path"]: f["sha256"] for f in files} if isinstance(files, list) else {k: v["sha256"] for k, v in files.items()}
        if rel in want and hashlib.sha256(open(full, "rb").read()).hexdigest() != want[rel]:
            raise RuntimeError(f"{full}: sha256 mismatch")
        return np.load(full, allow_pickle=True)
    raise FileNotFoundError(rel)


def fig1_multicode_shocks():
    """Fig. 1: 3x3 classical 1D shock gallery (Sod N=512, Shu–Osher N=1024, Woodward–Colella N=2048)
    comparing luna-cpp moving & static against LUNA, AREPO, GIZMO MFM, and exact / AthenaK PPMX."""
    apply_style()
    fig, axes = plt.subplots(3, 3, figsize=(FIGSIZE[0] * 3, FIGSIZE[1] * 2.65))
    fig.subplots_adjust(wspace=0.24, hspace=0.24)

    rows_cfg = [
        ("toro-1", 512, (0.0, 1.0), "arepo-wide", "exact", "(a)", "(b)", "(c)"),
        ("shu-osher", 1024, (-4.5, 4.8), "arepo-wide", "shu_osher", "(d)", "(e)", "(f)"),
        ("woodward-colella", 2048, (0.45, 1.0), "arepo", "woodward_colella", "(g)", "(h)", "(i)"),
    ]

    for r_idx, (prob, n, xlim, arepo_ser, ref_kind, ta, tb, tc) in enumerate(rows_cfg):
        ax_rho, ax_u, ax_p = axes[r_idx, 0], axes[r_idx, 1], axes[r_idx, 2]
        row_axes = [ax_rho, ax_u, ax_p]

        # Reference curve (Exact Riemann for Sod; LUNA high-res + AthenaK PPMX 16384 for SO & WC)
        if ref_kind == "exact":
            e = np.linspace(xlim[0], xlim[1], 8001)
            xe = 0.5 * (e[:-1] + e[1:])
            We = pr1d.exact(prob, e[:-1], e[1:])
            for j, ax in enumerate(row_axes):
                ax.plot(xe, We[j], color="0.15", lw=2.0, ls="-", label="Exact / AthenaK", zorder=1.5)
        else:
            lr = reference_file(f"luna/{ref_kind}/{ref_kind}_mc.npz")
            box = pr1d.problem(prob)["box"]
            xr = box[0] + (np.arange(lr["rho"].size) + 0.5) * (box[1] - box[0]) / lr["rho"].size
            ak_file = "athenak/shu_osher/so_ppmx_rk4_16384.npz" if ref_kind == "shu_osher" else "athenak/woodward_colella/a9_ppmx_rk4_16384.npz"
            ak_rho = reference_file(ak_file)["ref_rho"]
            xak = box[0] + (np.arange(ak_rho.size) + 0.5) * (box[1] - box[0]) / ak_rho.size
            ax_rho.plot(xak, ak_rho, color="0.15", lw=2.0, ls="-", label="Exact / AthenaK", zorder=1.5)
            ax_u.plot(xr, lr["u"], color="0.15", lw=2.0, ls="-", zorder=1.5)
            ax_p.plot(xr, lr["p"], color="0.15", lw=2.0, ls="-", zorder=1.5)

        curves = [
            (CODES_ROWS, "gizmo-mfm-gku", "GIZMO MFM", C_PURPLE, ":", 1.35, 2.0),
            (CODES_ROWS, arepo_ser, "AREPO", C_RED, "-.", 1.5, 2.3),
            (LAD_RUNS, "luna-mc", "LUNA", C_BLUE, "-", 1.65, 2.5),
            (LAD_RUNS, "static", "luna-cpp static", C_ORANGE, "--", 1.65, 2.7),
            (LAD_RUNS, "moving", "luna-cpp moving", C_GREEN, "-", 1.9, 3.0),
        ]
        for root, ser, lbl, col, ls, lw, zo in curves:
            x, rho, u, P = load_1d_run(root, ser, prob, n)
            m = (x >= xlim[0] - 0.02) & (x <= xlim[1] + 0.02)
            for ax, y in zip(row_axes, (rho, u, P)):
                ax.plot(x[m], y[m], color=col, ls=ls, lw=lw, label=lbl, zorder=zo)

        ax_rho.set_ylabel(r"Density $\rho$")
        ax_u.set_ylabel(r"Velocity $v_x$")
        ax_p.set_ylabel(r"Pressure $P$")
        for ax, t_lbl in zip(row_axes, (ta, tb, tc)):
            ax.set_xlim(*xlim)
            ax.set_xlabel(r"Position $x$")
            decorate(ax)
            tx = 0.96 if (r_idx == 0 and ax is ax_rho) else (0.72 if (r_idx == 0 and ax is ax_u) else 0.04)
            ty = 0.14 if (r_idx == 0 and ax is ax_u) else 0.94
            va = "bottom" if ty < 0.5 else "top"
            ha = "right" if tx > 0.8 else "left"
            tag(ax, t_lbl, x=tx, y=ty, ha=ha, va=va)

    # Split concise 3-item legends across panels (a) and (b) in empty regions so zero curves collide
    h_all, l_all = axes[0, 0].get_legend_handles_labels()
    # Order: Exact/AthenaK (0), GIZMO MFM (1), AREPO (2), LUNA (3), static (4), moving (5)
    legend(axes[0, 0], handles=[h_all[5], h_all[4], h_all[3]], labels=[l_all[5], l_all[4], l_all[3]],
           loc="lower left", fontsize=11)
    legend(axes[0, 1], handles=[h_all[2], h_all[1], h_all[0]], labels=[l_all[2], l_all[1], l_all[0]],
           loc="upper left", fontsize=11)

    save_both(fig, "fig1_multicode_shocks")


def fig2_titarev_toro_leblanc():
    """Fig. 2: 2x2 extreme moving-mesh advantage on Titarev–Toro (shock-entropy wave train)
    and LeBlanc (10^9 pressure ratio shock tube)."""
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(FIGSIZE[0] * 2, FIGSIZE[1] * 2))
    fig.subplots_adjust(wspace=0.25, hspace=0.26)

    # --- Top row: Titarev–Toro (N = 2048) post-shock wave train + L1(rho) convergence ---
    ax_tt, ax_ttc = axes[0, 0], axes[0, 1]
    ak_tt = reference_file("athenak/titarev_toro/tt_ppmx_rk4_65536.npz")["ref_rho"]
    x_ak = -5.0 + (np.arange(ak_tt.size) + 0.5) * 10.0 / ak_tt.size
    w_tt = (-2.2, 0.2)
    m_ak = (x_ak >= w_tt[0]) & (x_ak <= w_tt[1])
    ax_tt.plot(x_ak[m_ak], ak_tt[m_ak], color="0.20", lw=1.9, ls="-", label="AthenaK PPMX", zorder=1.5)

    for root, ser, lbl, col, ls, lw, zo in [
        (LAD_RUNS, "luna-mc", "LUNA", C_BLUE, "-", 1.5, 2.2),
        (LAD_RUNS, "static", "luna-cpp static", C_ORANGE, "--", 1.5, 2.4),
        (CODES_ROWS, "arepo-wide", "AREPO", C_RED, "-.", 1.5, 2.6),
        (LAD_RUNS, "moving", "luna-cpp moving", C_GREEN, "-", 1.9, 3.0),
    ]:
        x, rho, *_ = load_1d_run(root, ser, "titarev-toro", 2048)
        m = (x >= w_tt[0] - 0.05) & (x <= w_tt[1] + 0.05)
        ax_tt.plot(x[m], rho[m], color=col, ls=ls, lw=lw, label=lbl, zorder=zo)

    ax_tt.set_xlim(*w_tt)
    ax_tt.set_ylim(1.12, 1.82)
    ax_tt.set_xlabel(r"Position $x$")
    ax_tt.set_ylabel(r"Density $\rho$")
    decorate(ax_tt)
    tag(ax_tt, "(a)", x=0.035, y=0.94)
    h_tt, l_tt = ax_tt.get_legend_handles_labels()
    # Split 5 items into 3 in (a) [moving, static, LUNA] and 3 in (b) [AthenaK PPMX, AREPO, GIZMO MFM]
    legend(ax_tt, handles=[h_tt[4], h_tt[2], h_tt[1]], labels=[l_tt[4], l_tt[2], l_tt[1]],
           loc="lower left", fontsize=11, ncol=2, columnspacing=0.9)

    # Panel (b): Titarev–Toro L1(rho) vs N across codes
    suite_json = json.load(open("/ptmp/uli/luna-cpp-codes-suite/runs/score/1d/suite1d.json"))
    by_ser = defaultdict(list)
    for r in suite_json:
        if r["problem"] == "titarev-toro" and r.get("reached", 1) and r["L1"][0] is not None:
            by_ser[r["series"]].append((int(r["N"]), float(r["L1"][0])))
    lad_res = lad.orders(json.load(open(LADDER_JSON)))
    for ser, lbl, col, ls, mk in [
        ("luna-mc", "LUNA", C_BLUE, "-", "o"),
        ("static", "luna-cpp static", C_ORANGE, "--", "s"),
        ("moving", "luna-cpp moving", C_GREEN, "-", "^"),
    ]:
        o = lad_res[("titarev-toro", ser, 0)]
        keep = [i for i, n_i in enumerate(o["N"]) if 512 <= n_i <= 16384]
        ax_ttc.loglog([o["N"][i] for i in keep], [o["L1"][i] for i in keep],
                      color=col, ls=ls, marker=mk, ms=6, lw=1.9, label=lbl)
    for ser, lbl, col, ls, mk in [
        ("arepo-wide", "AREPO", C_RED, "-.", "D"),
        ("gizmo-mfm-gku", "GIZMO MFM", C_PURPLE, ":", "v"),
    ]:
        pts = sorted(p for p in by_ser[ser] if 512 <= p[0] <= 16384)
        if pts:
            ax_ttc.loglog([p[0] for p in pts], [p[1] for p in pts],
                          color=col, ls=ls, marker=mk, ms=5.8, lw=1.7, label=lbl)

    ax_ttc.set_xscale("log", base=2)
    ax_ttc.set_xticks([512, 1024, 2048, 4096, 8192, 16384])
    ax_ttc.set_xticklabels(["512", "1024", "2048", "4096", "8192", "16384"])
    ax_ttc.minorticks_off()
    ax_ttc.set_ylim(4e-3, 5e-1)
    ax_ttc.set_xlabel(r"Cells $N$")
    ax_ttc.set_ylabel(r"Density error $L_1(\rho)$")
    decorate(ax_ttc)
    ax_ttc.minorticks_off()
    tag(ax_ttc, "(b)", x=0.95, y=0.94, ha="right")
    h_ttc, l_ttc = ax_ttc.get_legend_handles_labels()
    legend(ax_ttc, handles=[h_tt[0], h_ttc[3], h_ttc[4]], labels=[l_tt[0], l_ttc[3], l_ttc[4]],
           loc="lower left", fontsize=11)

    # --- Bottom row: LeBlanc shock tube (10^9 energy jump) at N = 1024 ---
    ax_lb, ax_lbz = axes[1, 0], axes[1, 1]
    e_lb = np.linspace(0.0, 1.0, 16001)
    x_lbe = 0.5 * (e_lb[:-1] + e_lb[1:])
    rho_lbe = pr1d.exact("leblanc", e_lb[:-1], e_lb[1:])[0]

    ax_lb.semilogy(x_lbe, rho_lbe, color="0.15", lw=2.0, ls="-", label="Exact")
    w_lbz = (0.56, 0.80)
    m_ez = (x_lbe >= w_lbz[0]) & (x_lbe <= w_lbz[1])
    ax_lbz.semilogy(x_lbe[m_ez], rho_lbe[m_ez], color="0.15", lw=2.0, ls="-", label="Exact")

    for root, ser, lbl, col, ls, lw, mk in [
        (LAD_RUNS, "luna-mc", "LUNA", C_BLUE, "-", 1.65, "o"),
        (LAD_RUNS, "static", "luna-cpp static", C_ORANGE, "--", 1.65, "s"),
        (CODES_ROWS, "arepo-x-wide", "AREPO", C_RED, "-.", 1.6, "D"),
        (CODES_ROWS, "gizmo-mfm-gku", "GIZMO MFM", C_PURPLE, ":", 1.5, "v"),
        (LAD_RUNS, "moving", "luna-cpp moving", C_GREEN, "-", 2.0, "^"),
    ]:
        x, rho, *_ = load_1d_run(root, ser, "leblanc", 1024)
        ax_lb.semilogy(x, rho, color=col, ls=ls, lw=lw, label=lbl)
        mz = (x >= w_lbz[0]) & (x <= w_lbz[1])
        step_mk = max(1, int(mz.sum()) // 18)
        ax_lbz.semilogy(x[mz], rho[mz], color=col, ls=ls, lw=lw, marker=mk, ms=4.8,
                        markevery=step_mk, label=lbl)

    ax_lb.set_xlim(0.0, 1.0)
    ax_lb.set_ylim(5e-4, 3.0)
    ax_lb.set_xlabel(r"Position $x$")
    ax_lb.set_ylabel(r"Density $\rho$")
    decorate(ax_lb)
    tag(ax_lb, "(c)", x=0.95, y=0.94, ha="right")
    h_lb, l_lb = ax_lb.get_legend_handles_labels()
    # Order: Exact (0), LUNA (1), static (2), AREPO (3), GIZMO MFM (4), moving (5)
    legend(ax_lb, handles=[h_lb[5], h_lb[2], h_lb[1]], labels=[l_lb[5], l_lb[2], l_lb[1]],
           loc="lower left", fontsize=11)

    ax_lbz.set_xlim(*w_lbz)
    ax_lbz.set_ylim(7e-4, 0.25)
    ax_lbz.set_xlabel(r"Position $x$")
    ax_lbz.set_ylabel(r"Density $\rho$")
    decorate(ax_lbz)
    tag(ax_lbz, "(d)", x=0.04, y=0.10, va="bottom")
    h_lbz, l_lbz = ax_lbz.get_legend_handles_labels()
    legend(ax_lbz, handles=[h_lbz[0], h_lbz[3], h_lbz[4]], labels=[l_lbz[0], l_lbz[3], l_lbz[4]],
           loc="upper right", fontsize=11)

    save_both(fig, "fig2_titarev_toro_leblanc")


def load_vortex_rows():
    out = {}
    for path, keys in ((f"{VORTEX_LOGS}/n-vortex-31920446.out", ("mov", "sta")),
                       (f"{VORTEX_LOGS}/fin-norm-31922276.out", ("tp",))):
        for line in open(path):
            m = re.search(r"vortex (\S+) nx=(\d+) gen .*\| avg (\S+) (\S+) (\S+) \| field0 \S+ \S+ \S+ \| exact0 (\S+) (\S+) (\S+)", line)
            if m and m.group(1) in keys:
                g = m.groups()
                out[g[0], int(g[1])] = [float(a) for a in g[2:5]]
    in_grad16 = False
    for line in open(VORTEX_ONEPASS):
        if line.startswith("--- "):
            in_grad16 = "grad16 passes=1" in line
            continue
        if not in_grad16:
            continue
        m = re.search(r"nx=(\d+):.*\| avg (\S+) (\S+) (\S+) \|", line)
        if m:
            g = m.groups()
            out["onep", int(g[0])] = [float(a) for a in g[1:4]]
    return out


def fig3_moving_convergence():
    """Fig. 3: 1x2 second-order moving-mesh convergence:
    (a) 1D smooth simple wave & acoustic wave L1(rho) vs N;
    (b) 3D nonlinear Yee isentropic vortex L1(rho) vs n_x comparing 1-pass ALE vs 2-pass Heun vs removed 1-flux."""
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIGSIZE[0] * 2, FIGSIZE[1]))
    fig.subplots_adjust(wspace=0.25)

    # --- (a) 1D smooth nonlinear simple-wave convergence ---
    lad_res = lad.orders(json.load(open(LADDER_JSON)))
    for ser, lbl, col, ls, mk, mfc in [
        ("luna-mc", "LUNA", C_BLUE, "-", "o", C_BLUE),
        ("static", "luna-cpp static", C_ORANGE, "--", "s", "none"),
        ("moving", "luna-cpp moving", C_GREEN, "-", "^", C_GREEN),
    ]:
        o = lad_res[("simple-wave", ser, 0)]
        keep = [i for i, n_i in enumerate(o["N"]) if 256 <= n_i <= 16384]
        ns = np.array([o["N"][i] for i in keep], float)
        ys = np.array([o["L1"][i] for i in keep], float)
        ax1.loglog(ns, ys, color=col, ls=ls, marker=mk, ms=6.2, lw=2.0, markerfacecolor=mfc, label=lbl)

    ns_ref = np.array([256.0, 16384.0])
    y0_ref = 7.0e-5
    ax1.loglog(ns_ref, y0_ref * (ns_ref / ns_ref[0]) ** -2, color=C_GRAY, ls=":", lw=1.5, label=r"slope $-2$")
    ax1.set_xscale("log", base=2)
    ticks_1d = [256, 512, 1024, 2048, 4096, 8192, 16384]
    ax1.set_xticks(ticks_1d)
    ax1.set_xticklabels([str(t) for t in ticks_1d])
    ax1.minorticks_off()
    ax1.set_xlabel(r"Cells $N$")
    ax1.set_ylabel(r"Density error $L_1(\rho)$")
    decorate(ax1)
    ax1.minorticks_off()
    tag(ax1, "(a)", x=0.04, y=0.10, va="bottom")
    legend(ax1, loc="upper right", fontsize=11.5)

    # --- (b) 3D Yee isentropic vortex: 1-pass midpoint ALE vs 2-pass Heun vs 1-flux ---
    vr = load_vortex_rows()
    nx = np.array([32, 64, 128, 256], int)
    d_luna = reference_file("luna/yee_vortex/yee_vortex_convergence.npz")
    pick = (d_luna["dim"] == 3) & (d_luna["limiter"] == 1) & (d_luna["vx"] == 0) & (d_luna["cfl"] == 0.8) & (d_luna["ic_quad"] == 8)
    order_l = np.argsort(d_luna["nx"][pick])
    ax2.loglog(d_luna["nx"][pick][order_l], d_luna["avg_rho_L1"][pick][order_l],
               color=C_BLUE, ls="-", marker="o", ms=6.2, lw=2.0, label="LUNA")

    ax2.loglog(nx, [vr["sta", int(n)][0] for n in nx],
               color=C_ORANGE, ls="--", marker="s", ms=6.2, lw=1.9, markerfacecolor="none", label="static Voronoi")
    ax2.loglog(nx, [vr["mov", int(n)][0] for n in nx],
               color=C_RED, ls="-.", marker="v", ms=6.0, lw=1.8, label="1-flux naive")
    ax2.loglog(nx, [vr["tp", int(n)][0] for n in nx],
               color=C_GREEN, ls="-", marker="D", ms=6.2, lw=2.0, label="2-pass Heun")
    ax2.loglog(nx, [vr["onep", int(n)][0] for n in nx],
               color="#111111", ls=":", marker="^", ms=6.8, lw=2.1, markerfacecolor="none", mew=1.8, label="1-pass ALE")

    nx_ref = np.array([32.0, 256.0])
    ax2.loglog(nx_ref, 5.2e-3 * (nx_ref / 32.0) ** -2, color=C_GRAY, ls=":", lw=1.5)
    ax2.loglog(nx_ref, 2.5e-3 * (nx_ref / 32.0) ** -1, color="0.55", ls="--", lw=1.2, label=r"slope $-1$")

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(nx)
    ax2.set_xticklabels([f"${n}^3$" for n in nx])
    ax2.minorticks_off()
    ax2.set_xlim(27, 300)
    ax2.set_ylim(5e-6, 3.0e-2)
    ax2.set_xlabel(r"Grid size $n_x^3$")
    ax2.set_ylabel(r"Density error $L_1(\rho)$")
    decorate(ax2)
    ax2.minorticks_off()
    tag(ax2, "(b)", x=0.04, y=0.08, va="bottom")
    h2, l2_lbl = ax2.get_legend_handles_labels()
    # Show the 4 new curves in (b) [1-pass ALE, 2-pass Heun, 1-flux naive, slope -1]; LUNA & static & slope -2 are in (a)
    legend(ax2, handles=[h2[4], h2[3], h2[2], h2[5]], labels=[l2_lbl[4], l2_lbl[3], l2_lbl[2], l2_lbl[5]],
           loc="upper right", fontsize=11.5)

    save_both(fig, "fig3_moving_convergence_1pass_2pass")


def kh_reconstruct(kind, t_str, n, m=1024):
    if kind == "luna":
        rho = np.load(f"{KH_FIELDS}/field_luna_t{t_str}_{n}.npz")["rho"]
        if rho.shape[0] > m:
            step = rho.shape[0] // m
            return rho[::step, ::step]
        return rho
    rows = np.fromfile(f"{KH_FIELDS}/field_{kind}_t{t_str}_{n}.bin").reshape(-1, 7)
    grad = np.fromfile(f"{KH_FIELDS}/field_{kind}_t{t_str}_{n}.grad.bin").reshape(-1, 2)
    at = (np.arange(m) + 0.5) / m
    x, y = np.meshgrid(at, at, indexing="ij")
    pix = np.c_[x.ravel(), y.ravel()]
    near = cKDTree(rows[:, :2] % 1.0, boxsize=1.0).query(pix, workers=-1)[1]
    d = (pix - rows[near, 2:4] + 0.5) % 1.0 - 0.5
    return (rows[near, 5] + (grad[near] * d).sum(1)).reshape(m, m)


def parse_kh_table():
    runs = {}
    part = 0
    for line in open(KH_TABLE):
        if line.startswith("L1 at t = 1.5"):
            break
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not line.startswith("|") or cells[0] in ("series", "---"):
            continue
        if part == 0:
            runs.setdefault(cells[0], []).append((float(cells[1]), float(cells[3]), float(cells[5])))
    return {k: np.array(v) for k, v in runs.items()}


def fig4_kh_growth():
    """Fig. 4: 1x3 2D moving-Voronoi Kelvin–Helmholtz instability (McNally et al. 2012):
    (a) 2048^2 moving-Voronoi density roll-up at t = 2.5;
    (b) zoomed billow at t = 1.5 showing sharp contact;
    (c) mode-amplitude growth error max |e| vs McNally et al. (2012) reference curve."""
    apply_style()
    fig = plt.figure(figsize=(FIGSIZE[0] * 3, FIGSIZE[1]), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.08])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    rho_full = kh_reconstruct("moving", "2.5", 2048, m=1024)
    im0 = ax0.imshow(rho_full.T, origin="lower", extent=(0, 1, 0, 1), cmap="magma",
                     vmin=0.9, vmax=2.1, aspect="equal")
    ax0.set_xlabel(r"Position $x$")
    ax0.set_ylabel(r"Position $y$")
    decorate(ax0)
    ax0.grid(False)
    tag(ax0, "(a)", x=0.04, y=0.94, color="white")

    # Zoomed billow at t = 1.5 with Voronoi mesh edges from 1024^2 run
    win_x, win_y = (0.27, 0.57), (0.11, 0.41)
    rows1024 = np.fromfile(f"{KH_FIELDS}/field_moving_t1.5_1024.bin").reshape(-1, 7)
    grad1024 = np.fromfile(f"{KH_FIELDS}/field_moving_t1.5_1024.grad.bin").reshape(-1, 2)
    m_z = 600
    gx = win_x[0] + (np.arange(m_z) + 0.5) * (win_x[1] - win_x[0]) / m_z
    gy = win_y[0] + (np.arange(m_z) + 0.5) * (win_y[1] - win_y[0]) / m_z
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    pix = np.c_[X.ravel(), Y.ravel()]
    near = cKDTree(rows1024[:, :2] % 1.0, boxsize=1.0).query(pix % 1.0, workers=-1)[1]
    d = (pix - rows1024[near, 2:4] + 0.5) % 1.0 - 0.5
    rho_zoom = (rows1024[near, 5] + (grad1024[near] * d).sum(1)).reshape(m_z, m_z)
    im1 = ax1.imshow(rho_zoom.T, origin="lower", extent=(*win_x, *win_y), cmap="magma",
                     vmin=0.9, vmax=2.1, aspect="equal")

    # Subtle Voronoi wireframe inside a smaller sub-window or directly at 256^2/512^2 if available;
    # at 1024^2 in a 0.30x0.30 window (~90,000 cells) edges are ~2 px, so fade gently
    pts = rows1024[:, :2] % 1.0
    pad = 0.02
    keep = ((pts[:, 0] > win_x[0] - pad) & (pts[:, 0] < win_x[1] + pad)
            & (pts[:, 1] > win_y[0] - pad) & (pts[:, 1] < win_y[1] + pad))
    vor = Voronoi(pts[keep])
    ridges = np.array([r for r in vor.ridge_vertices if min(r) >= 0])
    segs = vor.vertices[ridges]
    in_w = ((segs[:, :, 0].max(1) > win_x[0]) & (segs[:, :, 0].min(1) < win_x[1])
            & (segs[:, :, 1].max(1) > win_y[0]) & (segs[:, :, 1].min(1) < win_y[1]))
    ax1.add_collection(LineCollection(segs[in_w], colors=(1.0, 1.0, 1.0, 0.14), linewidths=0.22, rasterized=True))

    ax1.set_xlim(*win_x)
    ax1.set_ylim(*win_y)
    ax1.set_xlabel(r"Position $x$")
    ax1.set_ylabel(r"Position $y$")
    decorate(ax1)
    ax1.grid(False)
    tag(ax1, "(b)", x=0.04, y=0.94, color="k")

    cb = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.02)
    cb.set_label(r"Density $\rho$")

    # Panel (c): McNally et al. (2012) mode growth error vs N
    kh_runs = parse_kh_table()
    for key_s, lbl, col, ls, mk, mfc in [
        ("luna", "LUNA", C_BLUE, "-", "o", C_BLUE),
        ("static", "static Voronoi", C_ORANGE, "--", "s", "none"),
        ("moving", "1-flux naive", C_RED, "-.", "v", C_RED),
        ("moving-twoflux", "2-pass Heun", C_GREEN, "-", "^", C_GREEN),
    ]:
        r = kh_runs[key_s]
        ax2.loglog(r[:, 0], r[:, 2], color=col, ls=ls, marker=mk, ms=6.2, lw=2.0,
                   markerfacecolor=mfc, label=lbl)
    ns_ref = np.array([128.0, 2048.0])
    ax2.loglog(ns_ref, 3.5e-2 * (ns_ref / 128.0) ** -2, color=C_GRAY, ls=":", lw=1.5, label=r"slope $-2$")
    ax2.set_xscale("log", base=2)
    ticks_kh = [64, 128, 256, 512, 1024, 2048]
    ax2.set_xticks(ticks_kh)
    ax2.set_xticklabels([str(t) for t in ticks_kh])
    ax2.minorticks_off()
    ax2.set_xlabel(r"Cells per side $N$")
    ax2.set_ylabel(r"KH mode-amplitude error $\max\,|e(t)|$")
    decorate(ax2)
    ax2.minorticks_off()
    tag(ax2, "(c)", x=0.04, y=0.08, va="bottom")
    legend(ax2, loc="upper right", fontsize=11.0)

    save_both(fig, "fig4_kh_growth")


def load_sedov_hdf5(folder):
    path = sorted(glob.glob(f"{folder}/snapdir_*/*.hdf5"))[-1]
    with h5py.File(path, "r") as f:
        c = f["cells"]
        pos = np.stack([np.asarray(c[a][...], float) for a in "xyz"])
        vol = np.asarray(c["volume"][...], float)
        rho = np.asarray(c["density"][...], float).ravel()
        v = np.stack([np.asarray(c[f"velocity_{a}"][...], float).ravel() for a in "xyz"])
        P = np.asarray(c["pressure"][...], float).ravel()
        t = float(c.attrs["time"])
    return pos, vol, rho, v, P, t


def load_sedov_luna_npz(path):
    z = np.load(path)
    U = np.asarray(z["U"], float)  # (5, N, N, N)
    n = U.shape[1]
    rho = U[0]
    vx, vy, vz = U[1] / rho, U[2] / rho, U[3] / rho
    P = (5.0 / 3.0 - 1.0) * (U[4] - 0.5 * rho * (vx ** 2 + vy ** 2 + vz ** 2))
    g = (np.arange(n) + 0.5) * BOX_SEDOV / n
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    pos = np.stack([X.ravel(), Y.ravel(), Z.ravel()])
    vol = np.full(n ** 3, (BOX_SEDOV / n) ** 3)
    v = np.stack([vx.ravel(), vy.ravel(), vz.ravel()])
    return pos, vol, rho.ravel(), v, P.ravel(), float(z["t"])


def sedov_plane_polygons(pos, rho, window, z_pc=25.0, pad=2.2):
    p = pos * KPC / PC
    (x0, x1), (y0, y1) = window
    keep = ((p[0] > x0 - pad) & (p[0] < x1 + pad)
            & (p[1] > y0 - pad) & (p[1] < y1 + pad)
            & (np.abs(p[2] - z_pc) < pad))
    pts = p[:, keep].T
    n_cm3 = rho[keep] * UNIT_RHO / MP
    vor = Voronoi(pts)
    edges = defaultdict(list)
    for (a, b), ridge in zip(vor.ridge_points, vor.ridge_vertices):
        if -1 in ridge:
            continue
        q = vor.vertices[ridge]
        z = q[:, 2] - z_pc
        if z.min() >= 0 or z.max() <= 0:
            continue
        i, j = np.where(z > 0)[0], np.where(z <= 0)[0]
        s_ = z[i][:, None] / (z[i][:, None] - z[j][None, :])
        cut = (q[i][:, None, :2] + s_[:, :, None] * (q[j][None, :, :2] - q[i][:, None, :2])).reshape(-1, 2)
        axis = cut - cut.mean(0)
        along = axis @ np.linalg.svd(axis, full_matrices=False)[2][0]
        ends = cut[[along.argmin(), along.argmax()]]
        edges[a].append(ends)
        edges[b].append(ends)
    polys, cols = [], []
    for cell, parts in edges.items():
        c = np.concatenate(parts)
        if c[:, 0].max() < x0 or c[:, 0].min() > x1 or c[:, 1].max() < y0 or c[:, 1].min() > y1:
            continue
        mid = c.mean(0)
        polys.append(c[np.argsort(np.arctan2(c[:, 1] - mid[1], c[:, 0] - mid[0]))])
        cols.append(n_cm3[cell])
    return polys, np.array(cols)


def sedov_shell_profile(pos, vol, rho, v, P, n_bins=128):
    edges = np.linspace(0.0, 22.0 * PC / KPC, n_bins + 1)
    d = pos - BOX_SEDOV / 2.0
    r = np.sqrt((d ** 2).sum(0))
    w = np.maximum(np.histogram(r, edges, weights=vol)[0], 1e-300)
    sh = lambda f: np.where(w > 1e-290, np.histogram(r, edges, weights=f * vol)[0] / w, np.nan)  # noqa: E731
    vr = (v * d).sum(0) / np.maximum(r, 1e-30)
    r_pc = 0.5 * (edges[1:] + edges[:-1]) * KPC / PC
    return r_pc, sh(rho) * UNIT_RHO / MP, sh(vr), sh(P) * UNIT_P


def fig5_sedov_3d():
    """Fig. 5: 2x2 3D moving-Voronoi Sedov–Taylor blast wave at 256^3 (t = 10^4 yr):
    (a) exact z = 25 pc planar Voronoi cross-section across the blast shell (1-pass ALE, 256^3);
    (b) radial number density n(r) showing evacuated cavity down to 10^-3 cm^-3;
    (c) radial velocity v_r(r);
    (d) radial pressure P(r) comparing 1-pass ALE, 2-pass Heun, static Voronoi, LUNA, and Sedov–Taylor."""
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(FIGSIZE[0] * 2, FIGSIZE[1] * 2), layout="constrained")

    p1 = load_sedov_hdf5(SEDOV_P1_256)
    p2 = load_sedov_hdf5(SEDOV_P2_256)
    ps = load_sedov_hdf5(SEDOV_STA_256)
    pl = load_sedov_luna_npz(SEDOV_LUNA_256)
    t = p1[5]

    # --- (a) Exact planar slice of 3D Voronoi cells through z = 25 pc ---
    ax0 = axes[0, 0]
    win = ((24.0, 41.0), (16.5, 33.5))
    polys, cols = sedov_plane_polygons(p1[0], p1[2], win, z_pc=25.0, pad=2.0)
    norm = matplotlib.colors.LogNorm(vmin=3e-3, vmax=4.5)
    pc = PolyCollection(polys, array=cols, cmap="magma", norm=norm,
                        edgecolors=(1.0, 1.0, 1.0, 0.22), linewidths=0.22, rasterized=True)
    ax0.add_collection(pc)
    ax0.set_xlim(*win[0])
    ax0.set_ylim(*win[1])
    ax0.set_aspect("equal")
    ax0.set_xlabel(r"$x$ [pc]")
    ax0.set_ylabel(r"$y$ [pc]")
    decorate(ax0)
    ax0.grid(False)
    tag(ax0, "(a)", x=0.04, y=0.94, color="white")
    cb = fig.colorbar(pc, ax=ax0, fraction=0.046, pad=0.02)
    cb.set_label(r"Number density $n$ [cm$^{-3}$]")

    # Exact Sedov–Taylor self-similar solution
    rho0, e0 = MP / UNIT_RHO, 1e51 / (1e10 * MSUN * 1e10)
    r_fine = np.linspace(0.05, 22.0, 3000) * PC / KPC
    rho_ex, u_ex, P_ex, R_s = exact_sedov.solution(r_fine, t, e0, rho0, 5.0 / 3.0)
    rf_pc = r_fine * KPC / PC
    Rs_pc = R_s * KPC / PC
    inside = rf_pc <= 21.5

    ax_n, ax_v, ax_P = axes[0, 1], axes[1, 0], axes[1, 1]
    ax_n.semilogy(rf_pc[inside], np.maximum(rho_ex[inside] * UNIT_RHO / MP, 1e-6),
                  color="0.15", lw=2.0, ls="-", label="Sedov–Taylor")
    ax_v.plot(rf_pc[inside], u_ex[inside], color="0.15", lw=2.0, ls="-", label="Sedov–Taylor")
    ax_P.semilogy(rf_pc[inside], np.maximum(P_ex[inside] * UNIT_P, 1e-20),
                  color="0.15", lw=2.0, ls="-", label="Sedov–Taylor")

    series = [
        (pl, "LUNA", C_BLUE, "-", 1.7),
        (ps, "static Voronoi", C_ORANGE, "--", 1.7),
        (p2, "moving, 2-pass Heun", C_RED, "-.", 1.8),
        (p1, "moving, 1-pass ALE", C_GREEN, "-", 2.0),
    ]
    for data, lbl, col, ls, lw in series:
        r_pc, n_sh, vr_sh, P_sh = sedov_shell_profile(*data[:5])
        ax_n.semilogy(r_pc, n_sh, color=col, ls=ls, lw=lw, label=lbl)
        ax_v.plot(r_pc, vr_sh, color=col, ls=ls, lw=lw, label=lbl)
        ax_P.semilogy(r_pc, P_sh, color=col, ls=ls, lw=lw, label=lbl)

    for ax, t_lbl in ((ax_n, "(b)"), (ax_v, "(c)"), (ax_P, "(d)")):
        ax.axvline(Rs_pc, color=C_GRAY, ls=":", lw=1.3)
        ax.set_xlim(0.0, 20.0)
        ax.set_xlabel(r"Radius $r$ [pc]")
        decorate(ax)
        tag(ax, t_lbl, x=0.04, y=0.94)

    ax_n.set_ylim(3e-4, 10.0)
    ax_n.set_ylabel(r"Number density $n$ [cm$^{-3}$]")
    h_sed, l_sed = ax_n.get_legend_handles_labels()
    # Order: Sedov-Taylor (0), LUNA (1), static Voronoi (2), moving 2-pass Heun (3), moving 1-pass ALE (4)
    legend(ax_n, handles=[h_sed[4], h_sed[3], h_sed[2]], labels=[l_sed[4], l_sed[3], l_sed[2]],
           loc="lower right", fontsize=11.2)

    ax_v.set_ylim(-20.0, 480.0)
    ax_v.set_ylabel(r"Radial velocity $v_r$ [km s$^{-1}$]")
    legend(ax_v, handles=[h_sed[1], h_sed[0]], labels=[l_sed[1], l_sed[0]],
           loc="upper left", fontsize=11.2)

    ax_P.set_ylim(2e-13, 3e-8)
    ax_P.set_ylabel(r"Pressure $P$ [erg cm$^{-3}$]")

    save_both(fig, "fig5_sedov_3d")


def parse_dims_1d_2d(dim):
    path = sorted(glob.glob(f"{DIMS_LOGS}/dims-{dim}-*.out"))[-1]
    ours, luna_d = {}, defaultdict(list)
    for block in re.split(r"^== ", open(path).read(), flags=re.M)[1:]:
        head = block.split("\n")[0].split()
        side = int(head[1])
        cells = side ** dim if dim > 1 else side
        if head[0] == "luna":
            perf = [float(x) for x in re.findall(r"perf = ([\d.]+) Mcells", block)]
            if perf:
                luna_d[cells].append(statistics.median(perf))
            continue
        if head[0] != "ours":
            continue
        mode = "static" if head[2] == "static" else head[2]
        whole = re.search(r"^ours: .*?M_cell_updates_per_s=([\d.]+)", block, re.M)
        if whole:
            ours[cells, mode] = float(whole[1])
    return ours, {c: statistics.median(v) for c, v in luna_d.items()}


def fig6_roofline_scaling():
    """Fig. 6: 2x2 GPU throughput & memory scaling across 1D, 2D, and 3D:
    (a) 1D & 2D A100 throughput (Mcell/s) across static, moving Voronoi, and LUNA;
    (b) 3D A100 throughput (Mcell/s): fixed-grid CUDA, LUNA Pallas, static Voronoi, 1-pass ALE, 2-pass Heun;
    (c) 3D peak GPU memory footprint (GB) vs resolution (single y-axis, 40 GiB A100 limit);
    (d) Forward, JVP (tangent), and VJP (adjoint) throughput (Mcell/s) across static & moving Voronoi."""
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(FIGSIZE[0] * 2, FIGSIZE[1] * 2))
    fig.subplots_adjust(wspace=0.26, hspace=0.28)

    # --- (a) 1D & 2D throughput vs total cell count ---
    ax_a = axes[0, 0]
    o1, l1 = parse_dims_1d_2d(1)
    o2, l2 = parse_dims_1d_2d(2)

    c1_l = sorted(l1)
    c1_s = sorted(c for (c, m) in o1 if m == "static")
    c2_l = sorted(l2)
    c2_s = sorted(c for (c, m) in o2 if m == "static")
    c2_m = sorted(c for (c, m) in o2 if m == "two-pass")

    ax_a.loglog(c1_l, [l1[c] for c in c1_l], color=C_BLUE, ls="-", marker="o", ms=5.8, lw=2.0, label="1D LUNA")
    ax_a.loglog(c1_s, [o1[c, "static"] for c in c1_s], color=C_ORANGE, ls="--", marker="s", ms=5.8, lw=2.0,
                markerfacecolor="none", label="1D luna-cpp")
    ax_a.loglog(c2_l, [l2[c] for c in c2_l], color=C_BLUE, ls="-.", marker="^", ms=5.8, lw=1.9, label="2D LUNA")
    ax_a.loglog(c2_s, [o2[c, "static"] for c in c2_s], color=C_ORANGE, ls=":", marker="D", ms=5.5, lw=1.9, label="2D static Voronoi")
    ax_a.loglog(c2_m, [o2[c, "two-pass"] for c in c2_m], color=C_GREEN, ls="-", marker="v", ms=5.8, lw=2.0, label="2D moving Voronoi")

    ax_a.set_xlabel(r"Total cells $N_{\rm cells}$")
    ax_a.set_ylabel(r"Throughput [Mcell s$^{-1}$]")
    ax_a.set_ylim(20, 8000)
    decorate(ax_a)
    tag(ax_a, "(a)", x=0.04, y=0.94)
    legend(ax_a, loc="lower right", fontsize=10.8)

    # --- (b) & (c) 3D A100 scan from docs/data/scan_1gpu_33661851.csv ---
    scan = defaultdict(dict)
    for row in csv.DictReader(open(SCAN_1GPU)):
        gps = float(row["gps"]) * 1e3 if row["gps"] and float(row["gps"]) > 0 else None  # Mcell/s
        gb = float(row["gb"]) if row["gb"] and float(row["gb"]) > 0 else None
        scan[row["mode"], row["precision"]][int(row["size"])] = (gps, gb)

    ax_b, ax_c = axes[0, 1], axes[1, 0]
    curves_3d = [
        (("grid", "FP64"), "fixed-grid CUDA (FP64)", C_RED, "-", "o", C_RED),
        (("luna", "FP64"), "LUNA Pallas (FP64)", C_BLUE, "-", "s", C_BLUE),
        (("static", "grad16"), "static Voronoi (grad16)", C_ORANGE, "--", "^", C_ORANGE),
        (("moving1p", "grad16"), "moving, 1-pass ALE", C_GREEN, "-", "D", C_GREEN),
        (("moving", "grad16"), "moving, 2-pass Heun", C_GREEN, "--", "D", "none"),
    ]
    sides_all = [32, 64, 128, 192, 256, 384, 512]
    for key_s, lbl, col, ls, mk, mfc in curves_3d:
        d_s = scan[key_s]
        have_t = sorted(s for s in d_s if d_s[s][0] is not None)
        have_m = sorted(s for s in d_s if d_s[s][1] is not None)
        if have_t:
            ax_b.loglog([s ** 3 for s in have_t], [d_s[s][0] for s in have_t],
                        color=col, ls=ls, marker=mk, ms=6.0, lw=2.0, markerfacecolor=mfc, label=lbl)
        if have_m:
            ax_c.loglog([s ** 3 for s in have_m], [d_s[s][1] for s in have_m],
                        color=col, ls=ls, marker=mk, ms=6.0, lw=2.0, markerfacecolor=mfc, label=lbl)

    ticks_3d = [32, 64, 128, 256, 512]
    for ax in (ax_b, ax_c):
        ax.set_xticks([s ** 3 for s in ticks_3d])
        ax.set_xticklabels([f"${s}^3$" for s in ticks_3d])
        ax.minorticks_off()
        ax.set_xlabel(r"Grid size $n_x^3$")
        decorate(ax)
        ax.minorticks_off()

    ax_b.set_ylabel(r"Throughput [Mcell s$^{-1}$]")
    ax_b.set_ylim(15, 5000)
    tag(ax_b, "(b)", x=0.04, y=0.94)
    hb, lb = ax_b.get_legend_handles_labels()
    # Order: fixed-grid CUDA (0), LUNA Pallas (1), static Voronoi (2), moving 1-pass ALE (3), moving 2-pass Heun (4)
    legend(ax_b, handles=[hb[0], hb[1], hb[2]], labels=[lb[0], lb[1], lb[2]],
           loc="lower right", fontsize=11)

    ax_c.axhline(42.4, color=C_GRAY, ls=":", lw=1.4, label="A100 40 GiB")
    ax_c.set_ylabel("Peak GPU memory [GB]")
    ax_c.set_ylim(0.004, 80.0)
    tag(ax_c, "(c)", x=0.04, y=0.94)
    hc, lc = ax_c.get_legend_handles_labels()
    legend(ax_c, handles=[hc[3], hc[4], hc[5]], labels=[lc[3], lc[4], lc[5]],
           loc="lower right", fontsize=11)

    # --- (d) Continuous Forward, Tangent (JVP), and Adjoint (VJP) throughput scaling vs cell count on A100 ---
    # Measured directly across 2D moving Voronoi (64^2..2048^2) and 3D moving Voronoi (16^3..64^3):
    ax_d = axes[1, 1]
    pts_2d = []
    for npz_p in ("/ptmp/uli/luna-cpp-paper/runs/kh_twin_cpp_moving_64_cic.npz",
                  "/ptmp/uli/luna-cpp-paper/runs/kh_twin_cpp_moving_128_cic.npz"):
        if os.path.isfile(npz_p):
            dz = np.load(npz_p)
            st = int(dz["steps"])
            nc = int(dz["n"]) ** 2
            pts_2d.append((nc,
                           nc / (float(np.median(dz["ms_forward"])) / st) / 1e3,
                           nc / (float(np.median(dz["ms_tangent"])) / st) / 1e3,
                           nc / (float(np.median(dz["ms_adjoint"])) / st) / 1e3))
    # Add 256^2 (job 33734503: 3340 steps, fwd 1775 ms, tan 4778 ms, adj 10303 ms)
    # plus 1024^2 and 2048^2 (jobs 33598781 & 33600595)
    pts_2d.extend([
        (256 ** 2, 65536 / (1775.0 / 3340.0) / 1e3, 65536 / (4778.0 / 3340.0) / 1e3, 65536 / (10303.0 / 3340.0) / 1e3),
        (1024 ** 2, 1048576 / 3.793 / 1e3, 1048576 / 9.249 / 1e3, 1048576 / 17.670 / 1e3),
        (2048 ** 2, 4194304 / 14.047 / 1e3, 4194304 / 35.207 / 1e3, 4194304 / 67.609 / 1e3),
    ])
    pts_2d.sort(key=lambda x: x[0])

    pts_3d = []
    for npz_p in ("/ptmp/uli/luna-cpp-paper/runs/fli_moving_16_sanity.npz",
                  "/ptmp/uli/luna-cpp-paper/runs/fli_cpp_moving_32.npz",
                  "/ptmp/uli/luna-cpp-paper/runs/fli_cpp_moving_64.npz"):
        if os.path.isfile(npz_p):
            dz = np.load(npz_p)
            st = int(dz["steps"])
            nc = int(dz["n"]) ** 3
            pts_3d.append((nc,
                           nc / (float(np.median(dz["ms_forward"])) / st) / 1e3,
                           nc / (float(dz["ms_tangent"]) / st) / 1e3,
                           nc / (float(np.median(dz["ms_adjoint"])) / st) / 1e3))
    pts_3d.sort(key=lambda x: x[0])

    c2 = [p[0] for p in pts_2d]
    ax_d.loglog(c2, [p[1] for p in pts_2d], color=C_BLUE, ls="-", marker="o", ms=5.8, lw=2.0, label="2D forward")
    ax_d.loglog(c2, [p[2] for p in pts_2d], color=C_ORANGE, ls="-", marker="s", ms=5.8, lw=2.0, label="2D tangent (JVP)")
    ax_d.loglog(c2, [p[3] for p in pts_2d], color=C_GREEN, ls="-", marker="^", ms=6.0, lw=2.0, label="2D adjoint (VJP)")

    if pts_3d:
        c3 = [p[0] for p in pts_3d]
        ax_d.loglog(c3, [p[1] for p in pts_3d], color=C_BLUE, ls="--", marker="o", ms=5.8, lw=1.8, markerfacecolor="none")
        ax_d.loglog(c3, [p[2] for p in pts_3d], color=C_ORANGE, ls="--", marker="s", ms=5.8, lw=1.8, markerfacecolor="none")
        ax_d.loglog(c3, [p[3] for p in pts_3d], color=C_GREEN, ls="--", marker="^", ms=6.0, lw=1.8, markerfacecolor="none",
                    label="3D moving (dashed)")

    ax_d.set_ylim(0.25, 600.0)
    ax_d.set_xlabel(r"Moving-Voronoi cells $N_{\rm cells}$")
    ax_d.set_ylabel(r"Throughput [Mcell s$^{-1}$]")
    decorate(ax_d)
    tag(ax_d, "(d)", x=0.04, y=0.94)
    legend(ax_d, loc="lower right", fontsize=10.8)

    save_both(fig, "fig6_roofline_scaling")


ALL_FUNCS = {
    "1": fig1_multicode_shocks,
    "2": fig2_titarev_toro_leblanc,
    "3": fig3_moving_convergence,
    "4": fig4_kh_growth,
    "5": fig5_sedov_3d,
    "6": fig6_roofline_scaling,
}


if __name__ == "__main__":
    targets = sys.argv[1:] or list(ALL_FUNCS.keys())
    for k in targets:
        ALL_FUNCS[k]()
