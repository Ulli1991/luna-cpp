"""Generate all 8 code-paper figures of LUNA++ (luna-cpp) into code_paper_figs/.

Strictly follows LUNA house style (scripts/figstyle.py + figure_critique_and_luna_style_2026-12-10.md)
and all Ulli requests:
- Curves named LUNA++ (LUNA++ moving, LUNA++ static, LUNA++ 1-pass ALE, LUNA++ 2-pass Heun) across ALL plots!
- apply_style(), decorate(ax), legend(ax) with frameon=False
- NO ax.set_title / fig.suptitle / prose banner boxes / bbox rectangles
- Bare quiet (a), (b), (c)... tags (fontsize=12, no bbox)
- NO twinx() dual y-axes, NO inset_axes(), NO ax.bar() bar charts, Unicode en-dashes (–)
- Strict power-of-two labels on x-axes everywhere (32, 64, 128, 256, 512, 1024...; 64^2..4096^2; 32^3..512^3)!
- Exact layouts & panel contents:
  * Fig. 1: 3x3 (Sod 512, Shu–Osher 1024, Woodward–Colella 2048 comparing LUNA++ moving & static, LUNA, AREPO,
    kernel-equilibrated GIZMO MFM, GIZMO MFV, OpenGadget-3 WC4 SPH, and Exact / AthenaK PPMX)
  * Fig. 2: 1x4 single row (a) Titarev–Toro wave train (2048 vs LUNA/AthenaK 65536), (b) Titarev–Toro L1(rho)
    vs 512..16384, (c) full LeBlanc shock tube (1024 mesh; 16384 equal-mass particles for MFM/MFV/OpenGadget-3),
    (d) LeBlanc contact & shock zoom — with ALL codes' legend ONLY in the right-most / bottom-right panel (d)!
  * Fig. 3: 1x2 (1D smooth wave 256..16384 + AREPO/AREPO2; 3D Yee vortex 32^3..256^3 1-pass ALE vs 2-pass Heun + AREPO/AREPO2)
  * Fig. 4: 1x3 with matched square axis boxes & dedicated colorbar cax: (a) 2048^2 KH roll-up, (b) 1024^2 billow zoom,
    (c) McNally et al. (2012) KH instability mode-amplitude growth M(t) across codes (LUNA++ moving & static, LUNA,
    AREPO, GIZMO MFM, GIZMO MFV, AthenaK PPMX, Pencil 4096^2)
  * Fig. 5: 1x4 single row with matched square axis boxes & dedicated colorbar cax (3D 256^3 Sedov slice + n(r), v_r(r), P(r))
  * Fig. 6: 3x2 (Gcell updates/s across 1D/2D/3D, 3D peak GPU memory, 2D & 3D Forward/JVP/VJP Gcell updates/s)
    with STRICT power-of-two x-axis ticks on every panel!
  * Fig. 7: 1x3 with matched square axis boxes & dedicated colorbar cax (2D moving-Voronoi KH twin seed inversion)
  * Fig. 8: 1x4 single row with matched square axis boxes & dedicated colorbar cax (3D moving-Voronoi Mach-3.5 field inference)
"""
import csv
import glob
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
from collections import defaultdict

import h5py
import matplotlib
import matplotlib.colors
import matplotlib.ticker
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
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
CODES_3D_OUT = "/ptmp/uli/luna-cpp-codes-suite/runs/3d/out"
AREPO2_CONV = "/ptmp/uli/luna-cpp-paper/arepo2_conv"
GIZMO_EQ_ROWS = "/ptmp/uli/luna-cpp-paper/gizmo_1d_eqmass/rows"
# OpenGadget-3 with DesNumNgb = 16 and MaxNumNgbDeviationRel = 1e-5 (its defaults, 7 and 0.01, put a floor under the error)
OG3_ROWS = "/ptmp/uli/luna-cpp-paper/og3_1d_16ngb/rows"
VORTEX3D_CLEAN_OUT = "/ptmp/uli/luna-cpp-paper/vortex3d_clean/out"
L1_1D_CACHE = "/ptmp/uli/luna-cpp-paper/l1_1d_cache.json"
VORTEX_LOGS = f"{VOR_RUNS}/build-1ddiag/logs"
VORTEX_ONEPASS = os.path.join(REPO, "docs", "data", "vortex_3d_onepass_33640877.txt")
KH_TABLE = f"{VOR_RUNS}/build-2d/runs/kh_table.md"
KH_FIELDS = f"{VOR_RUNS}/build-2d/runs"
KH_SUITE_SERIES = "/ptmp/uli/luna-cpp-codes-suite/runs/2d/series"
KH_LCPP_SERIES = "/ptmp/uli/luna-cpp-codes-suite/runs/lcpp/kh"
DIMS_LOGS = f"{VOR_RUNS}/build-roofline/logs"
SCAN_1GPU = os.path.join(REPO, "docs", "data", "scan_1gpu_33661851.csv")

SEDOV_P1_256 = "/ptmp/uli/ale-opt/ver-33663847/sedov_256_p1"
SEDOV_P2_256 = "/ptmp/uli/ale-verify/acc-33628077/sedov_256_p2"
SEDOV_STA_256 = "/ptmp/uli/voronoi-cpp-builds/build-limiters/sedov/static_face_256"
SEDOV_LUNA_256 = "/ptmp/uli/voronoi-cpp-builds/build-limiters/sedov/luna/luna1_256.npz"

# LUNA tab palette
C_BLUE = "#1f77b4"    # LUNA
C_ORANGE = "#ff7f0e"  # LUNA++ static / 2-pass
C_RED = "#d62728"     # AREPO / fixed-grid
C_GREEN = "#2ca02c"   # LUNA++ moving / 1-pass ALE
C_PURPLE = "#9467bd"  # GIZMO MFM
C_BROWN = "#8c564b"   # GIZMO MFV
C_CYAN = "#17becf"    # OpenGadget-3 (WC4 SPH)
C_PINK = "#e377c2"    # AthenaK
C_AREPO2 = "#c51b7d"  # AREPO2
C_GRAY = "0.35"

KPC, MSUN, YEAR, PC, MP = 3.08568e21, 1.98892e33, 3.15576e7, 3.08568e18, 1.67262e-24
UNIT_T = KPC / 1e5
UNIT_RHO = 1e10 * MSUN / KPC ** 3
UNIT_P = 1e10 * MSUN / (KPC * (KPC / 1e5) ** 2)
BOX_SEDOV = 0.05  # kpc


def save_both(fig, slug, tight=False):
    os.makedirs(OUT, exist_ok=True)
    pdf = os.path.join(OUT, f"{slug}.pdf")
    png = os.path.join(OUT, f"{slug}.png")
    kw = {"bbox_inches": "tight"} if tight else {}
    fig.savefig(pdf, **kw)
    fig.savefig(png, dpi=200, **kw)
    plt.close(fig)
    print(f"wrote {pdf} and {png}")


def tag(ax, label, x=0.035, y=0.94, color="k", ha="left", va="top"):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=12, color=color, ha=ha, va=va)


def load_1d_run(root, series, problem, n):
    ext = ".npz" if series.startswith("luna") else ".npy"
    path = f"{root}/{series}_{problem}_{n}{ext}"
    a, b, W = lad.cells(path, problem)
    return 0.5 * (a + b), W[0], W[1], W[2]


def measure_1d_l1_rho(root, series, problem, n, refs_1d):
    path = f"{root}/{series}_{problem}_{n}.npy"
    if not os.path.isfile(path):
        return None
    cache = {}
    if os.path.isfile(L1_1D_CACHE):
        try:
            cache = json.load(open(L1_1D_CACHE))
        except Exception:
            cache = {}
    mt = os.path.getmtime(path)
    entry = cache.get(path)
    if entry and entry.get("mtime") == mt:
        return entry.get("l1_rho")
    sc = lad.measure(root, series, problem, n, refs_1d)
    val = float(sc["L1"][0]) if (sc and sc["L1"][0] is not None) else None
    cache[path] = {"mtime": mt, "l1_rho": val}
    try:
        json.dump(cache, open(L1_1D_CACHE, "w"))
    except Exception:
        pass
    return val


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
    """Fig. 1: 3x3 classical 1D shock gallery (Sod 512, Shu–Osher 1024, Woodward–Colella 2048)
    comparing LUNA++ moving & static against LUNA, AREPO, kernel-equilibrated GIZMO MFM, GIZMO MFV,
    OpenGadget-3 (WC4 SPH), and Exact / AthenaK PPMX."""
    apply_style()
    fig, axes = plt.subplots(3, 3, figsize=(FIGSIZE[0] * 3, FIGSIZE[1] * 2.67), layout="constrained")

    rows_cfg = [
        ("toro-1", 512, (0.0, 1.0), "arepo-wide", "exact", "(a)", "(b)", "(c)"),
        ("shu-osher", 1024, (-4.5, 4.8), "arepo-wide", "shu_osher", "(d)", "(e)", "(f)"),
        ("woodward-colella", 2048, (0.45, 1.0), "arepo", "woodward_colella", "(g)", "(h)", "(i)"),
    ]

    for r_idx, (prob, n, xlim, arepo_ser, ref_kind, ta, tb, tc) in enumerate(rows_cfg):
        ax_rho, ax_u, ax_p = axes[r_idx, 0], axes[r_idx, 1], axes[r_idx, 2]
        row_axes = [ax_rho, ax_u, ax_p]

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
            ak_file = ("athenak/shu_osher/so_ppmx_rk4_16384.npz"
                       if ref_kind == "shu_osher"
                       else "athenak/woodward_colella/a9_ppmx_rk4_16384.npz")
            ak_rho = reference_file(ak_file)["ref_rho"]
            xak = box[0] + (np.arange(ak_rho.size) + 0.5) * (box[1] - box[0]) / ak_rho.size
            ax_rho.plot(xak, ak_rho, color="0.15", lw=2.0, ls="-", label="Exact / AthenaK", zorder=1.5)
            ax_u.plot(xr, lr["u"], color="0.15", lw=2.0, ls="-", zorder=1.5)
            ax_p.plot(xr, lr["p"], color="0.15", lw=2.0, ls="-", zorder=1.5)

        curves = []
        if os.path.isfile(f"{GIZMO_EQ_ROWS}/opengadget3-wc4_{prob}_{n}.npy"):
            curves.append((GIZMO_EQ_ROWS, "opengadget3-wc4", "OpenGadget-3", C_CYAN, ":", 1.5, 1.9))
        if os.path.isfile(f"{GIZMO_EQ_ROWS}/gizmo-mfv-eq_{prob}_{n}.npy"):
            curves.append((GIZMO_EQ_ROWS, "gizmo-mfv-eq", "GIZMO MFV", C_BROWN, "--", 1.45, 2.0))
        giz_mfm_root = GIZMO_EQ_ROWS if os.path.isfile(f"{GIZMO_EQ_ROWS}/gizmo-mfm-eq_{prob}_{n}.npy") else CODES_ROWS
        giz_mfm_ser = "gizmo-mfm-eq" if giz_mfm_root == GIZMO_EQ_ROWS else "gizmo-mfm-gku"
        curves.extend([
            (giz_mfm_root, giz_mfm_ser, "GIZMO MFM", C_PURPLE, ":", 1.65, 2.15),
            (CODES_ROWS, arepo_ser, "AREPO", C_RED, "-.", 1.55, 2.3),
            (LAD_RUNS, "luna-mc", "LUNA", C_BLUE, "-", 1.65, 2.5),
            (LAD_RUNS, "static", "LUNA++ static", C_ORANGE, "--", 1.65, 2.7),
            (LAD_RUNS, "moving", "LUNA++ moving", C_GREEN, "-", 1.95, 3.0),
        ])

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
            tx = 0.96 if (r_idx == 0 and ax in (ax_rho, ax_u, ax_p)) else 0.04
            ha = "right" if tx > 0.8 else "left"
            tag(ax, t_lbl, x=tx, y=0.94, ha=ha, va="top")

    # Clean non-overlapping 3-item legends split across row 0 (Sod) open whitespace
    by_lbl = dict(zip(*axes[0, 0].get_legend_handles_labels()[::-1]))
    h_by = {l: h for h, l in zip(*axes[0, 0].get_legend_handles_labels())}
    g1 = [k for k in ("LUNA++ moving", "LUNA++ static", "LUNA") if k in h_by]
    g2 = [k for k in ("AREPO", "GIZMO MFM", "GIZMO MFV") if k in h_by]
    g3 = [k for k in ("OpenGadget-3", "Exact / AthenaK") if k in h_by]
    legend(axes[0, 0], handles=[h_by[k] for k in g1], labels=g1, loc="lower left", fontsize=10.8)
    legend(axes[0, 1], handles=[h_by[k] for k in g2], labels=g2, loc="upper left", fontsize=10.8)
    legend(axes[0, 2], handles=[h_by[k] for k in g3], labels=g3, loc="lower left", fontsize=10.8)

    save_both(fig, "fig1_multicode_shocks")


def fig2_titarev_toro_leblanc():
    """Fig. 2: 1x4 single-row page-wide Lagrangian moving-mesh advantage in 1D:
    (a) post-shock high-frequency entropy wave train in Titarev–Toro (16384 across ALL codes vs AthenaK PPMX 65536);
    (b) Titarev–Toro L1(rho) convergence across ALL codes (512, 1024, 2048, 4096, 8192, 16384);
    (c) full LeBlanc shock tube (10^9 thermal-energy ratio, 16384 across ALL codes);
    (d) zoom around the LeBlanc contact and shock front (16384 across ALL codes) — legend ONLY in panel (d)."""
    apply_style()
    fig, (ax_tt, ax_ttc, ax_lbf, ax_lbz) = plt.subplots(1, 4, figsize=(24.0, 5.1), layout="constrained")

    ticks_tt = [512, 1024, 2048, 4096, 8192, 16384]
    mfv_eq_complete = all(
        os.path.isfile(f"{GIZMO_EQ_ROWS}/gizmo-mfv-eq_titarev-toro_{n_c}.npy") for n_c in ticks_tt
    )
    mfv_tt_root = GIZMO_EQ_ROWS if mfv_eq_complete else CODES_ROWS
    mfv_tt_ser = "gizmo-mfv-eq" if mfv_eq_complete else "gizmo-mfv-gku"

    # --- (a) Titarev–Toro post-shock wave train (16384 for ALL codes vs AthenaK 65536 reference) ---
    w_tt = (-2.2, 0.2)
    ak_tt = reference_file("athenak/titarev_toro/tt_ppmx_rk4_65536.npz")["ref_rho"]
    x_ak_tt = -5.0 + (np.arange(ak_tt.size) + 0.5) * 10.0 / ak_tt.size
    m_ak = (x_ak_tt >= w_tt[0] - 0.05) & (x_ak_tt <= w_tt[1] + 0.05)
    ax_tt.plot(x_ak_tt[m_ak], ak_tt[m_ak], color="0.15", lw=1.95, ls="-", zorder=1.6)

    tt_curves = []
    if os.path.isfile(f"{GIZMO_EQ_ROWS}/opengadget3-wc4_titarev-toro_16384.npy"):
        tt_curves.append((GIZMO_EQ_ROWS, "opengadget3-wc4", 16384, C_CYAN, ":", 1.45, 1.9))
    tt_curves.extend([
        (mfv_tt_root, mfv_tt_ser, 16384, C_BROWN, "--", 1.45, 2.05),
        (CODES_ROWS, "gizmo-mfm-gku", 16384, C_PURPLE, ":", 1.6, 2.2),
        (CODES_ROWS, "arepo-wide", 16384, C_RED, "-.", 1.55, 2.4),
        (LAD_RUNS, "luna-mc", 16384, C_BLUE, "-", 1.65, 2.55),
        (LAD_RUNS, "static", 16384, C_ORANGE, "--", 1.75, 2.75),
        (LAD_RUNS, "moving", 16384, C_GREEN, "-", 1.95, 3.0),
    ])
    for root, ser, n_tt, col, ls, lw, zo in tt_curves:
        x, rho, *_ = load_1d_run(root, ser, "titarev-toro", n_tt)
        m = (x >= w_tt[0] - 0.05) & (x <= w_tt[1] + 0.05)
        ax_tt.plot(x[m], rho[m], color=col, ls=ls, lw=lw, zorder=zo)

    ax_tt.set_xlim(*w_tt)
    ax_tt.set_ylim(1.16, 1.74)
    ax_tt.set_xlabel(r"Position $x$")
    ax_tt.set_ylabel(r"Density $\rho$")
    decorate(ax_tt)
    tag(ax_tt, "(a)", x=0.04, y=0.94)

    # --- (b) Titarev–Toro L1(rho) vs power-of-two N (512..16384 across ALL codes) ---
    refs_1d = lad.references("/raven/u/uli/voronoi-cpp/build-1d/runs/refs")
    lad_res = lad.orders(json.load(open(LADDER_JSON)))
    for ser, col, ls, mk in [
        ("luna-mc", C_BLUE, "-", "o"),
        ("static", C_ORANGE, "--", "s"),
        ("moving", C_GREEN, "-", "^"),
    ]:
        o = lad_res[("titarev-toro", ser, 0)]
        keep = [i for i, n_i in enumerate(o["N"]) if 512 <= n_i <= 16384]
        mfc = "none" if ser == "static" else col
        ax_ttc.loglog([o["N"][i] for i in keep], [o["L1"][i] for i in keep],
                      color=col, ls=ls, marker=mk, ms=5.8, lw=1.9, markerfacecolor=mfc)

    for root_s, ser, col, ls, mk in [
        (CODES_ROWS, "arepo-wide", C_RED, "-.", "D"),
        (CODES_ROWS, "gizmo-mfm-gku", C_PURPLE, ":", "v"),
        (mfv_tt_root, mfv_tt_ser, C_BROWN, "--", "p"),
        (GIZMO_EQ_ROWS, "opengadget3-wc4", C_CYAN, ":", "X"),
    ]:
        pts = []
        for n_i in ticks_tt:
            val = measure_1d_l1_rho(root_s, ser, "titarev-toro", n_i, refs_1d)
            if val is not None:
                pts.append((n_i, val))
        if pts:
            ax_ttc.loglog([p[0] for p in pts], [p[1] for p in pts],
                          color=col, ls=ls, marker=mk, ms=5.5, lw=1.65)

    ax_ttc.set_xscale("log", base=2)
    ax_ttc.set_xticks(ticks_tt)
    ax_ttc.set_xticklabels([str(t) for t in ticks_tt])
    ax_ttc.minorticks_off()
    ax_ttc.set_ylim(9e-4, 8.5e-1)
    ax_ttc.set_xlabel(r"Cells $N$")
    ax_ttc.set_ylabel(r"Density error $L_1(\rho)$")
    decorate(ax_ttc)
    ax_ttc.minorticks_off()
    tag(ax_ttc, "(b)", x=0.05, y=0.10, va="bottom")

    # --- (c) Full LeBlanc shock tube (16384 for ALL codes) & (d) Zoom around contact and shock front [0.45, 0.88] ---
    e_lb = np.linspace(0.0, 1.0, 16001)
    x_lbe = 0.5 * (e_lb[:-1] + e_lb[1:])
    rho_lbe = pr1d.exact("leblanc", e_lb[:-1], e_lb[1:])[0]
    ax_lbf.semilogy(x_lbe, rho_lbe, color="0.15", lw=2.0, ls="-")

    w_lb = (0.45, 0.88)
    m_ez = (x_lbe >= w_lb[0]) & (x_lbe <= w_lb[1])
    ax_lbz.semilogy(x_lbe[m_ez], rho_lbe[m_ez], color="0.15", lw=2.0, ls="-", label="Exact / AthenaK")

    lb_curves = [
        (GIZMO_EQ_ROWS, "opengadget3-wc4", 16384, "OpenGadget-3", C_CYAN, ":", 1.5, "X"),
        (GIZMO_EQ_ROWS, "gizmo-mfv-eq", 16384, "GIZMO MFV", C_BROWN, "--", 1.5, "p"),
        (GIZMO_EQ_ROWS, "gizmo-mfm-eq", 16384, "GIZMO MFM", C_PURPLE, ":", 1.65, "v"),
        (CODES_ROWS, "arepo-x-wide", 16384, "AREPO", C_RED, "-.", 1.6, "D"),
        (LAD_RUNS, "luna-mc", 16384, "LUNA", C_BLUE, "-", 1.65, "o"),
        (LAD_RUNS, "static", 16384, "LUNA++ static", C_ORANGE, "--", 1.65, "s"),
        (LAD_RUNS, "moving", 16384, "LUNA++ moving", C_GREEN, "-", 2.0, "^"),
    ]

    for root, ser, n_lb, lbl, col, ls, lw, mk in lb_curves:
        x, rho, *_ = load_1d_run(root, ser, "leblanc", n_lb)
        m_full = (x >= 0.0) & (x <= 1.0)
        ax_lbf.semilogy(x[m_full], rho[m_full], color=col, ls=ls, lw=lw)

        mz = (x >= w_lb[0] - 0.01) & (x <= w_lb[1] + 0.01)
        step_mk = max(1, int(mz.sum()) // 16)
        mfc = "none" if ser == "static" else col
        ax_lbz.semilogy(x[mz], rho[mz], color=col, ls=ls, lw=lw, marker=mk, ms=4.5,
                        markerfacecolor=mfc, markevery=step_mk, label=lbl)

    ax_lbf.set_xlim(0.0, 1.0)
    ax_lbf.set_ylim(5e-4, 2.0)
    ax_lbf.set_xlabel(r"Position $x$")
    ax_lbf.set_ylabel(r"Density $\rho$")
    decorate(ax_lbf)
    tag(ax_lbf, "(c)", x=0.04, y=0.08, va="bottom")

    ax_lbz.set_xlim(*w_lb)
    ax_lbz.set_ylim(5e-4, 0.45)
    ax_lbz.set_xlabel(r"Position $x$")
    ax_lbz.set_ylabel(r"Density $\rho$")
    decorate(ax_lbz)
    tag(ax_lbz, "(d)", x=0.04, y=0.08, va="bottom")

    # Ulli rule: "here only write all the codes legend in the bottom right panel" (panel d!)
    h_d, l_d = ax_lbz.get_legend_handles_labels()
    h_map = dict(zip(l_d, h_d))
    order_d = [k for k in ("LUNA++ moving", "LUNA++ static", "LUNA", "AREPO",
                           "GIZMO MFM", "GIZMO MFV", "OpenGadget-3", "Exact / AthenaK") if k in h_map]
    legend(ax_lbz, handles=[h_map[k] for k in order_d], labels=order_d,
           loc="upper right", fontsize=9.6, ncol=1, handlelength=1.6, labelspacing=0.25)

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


def norm3d_vortex_avg_rho(npy_path, nx_val):
    if not os.path.isfile(npy_path):
        return None
    cache = npy_path + ".norm3d_avg.json"
    if os.path.isfile(cache) and os.path.getmtime(cache) >= os.path.getmtime(npy_path):
        return float(json.load(open(cache))["avg_rho"])
    out = subprocess.check_output(
        [sys.executable, os.path.join(HERE, "norm3d.py"), "vortex", npy_path, str(nx_val)],
        text=True,
    )
    m = re.search(r"\| avg (\S+) (\S+) (\S+) \|", out)
    if not m:
        return None
    vals = {"avg_rho": float(m.group(1)), "avg_v": float(m.group(2)), "avg_P": float(m.group(3))}
    json.dump(vals, open(cache, "w"))
    return vals["avg_rho"]


def fig3_moving_convergence():
    """Fig. 3: 1x2 second-order moving-mesh convergence across ALL codes (LUNA++, LUNA, AREPO, AREPO2,
    GIZMO MFM, GIZMO MFV, OpenGadget-3):
    (a) 1D smooth simple wave L1(rho) vs Cells N (256..16384);
    (b) 3D nonlinear Yee isentropic vortex L1(rho) vs Cells N^3 (32^3..256^3)."""
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIGSIZE[0] * 2, FIGSIZE[1]), layout="constrained")

    ticks_1d = [256, 512, 1024, 2048, 4096, 8192, 16384]
    lad_res = lad.orders(json.load(open(LADDER_JSON)))
    for ser, lbl, col, ls, mk, mfc in [
        ("luna-mc", "LUNA", C_BLUE, "-", "o", C_BLUE),
        ("static", "LUNA++ static", C_ORANGE, "--", "s", "none"),
        ("moving", "LUNA++ moving", C_GREEN, "-", "^", C_GREEN),
    ]:
        o = lad_res[("simple-wave", ser, 0)]
        keep = [i for i, n_i in enumerate(o["N"]) if 256 <= n_i <= 16384]
        ns = np.array([o["N"][i] for i in keep], float)
        ys = np.array([o["L1"][i] for i in keep], float)
        ax1.loglog(ns, ys, color=col, ls=ls, marker=mk, ms=6.0, lw=1.95, markerfacecolor=mfc, label=lbl)

    refs_1d = lad.references("/raven/u/uli/voronoi-cpp/build-1d/runs/refs")
    arepo1_pts, arepo2_pts = [], []
    for n_a in ticks_1d:
        for root_a in (f"{AREPO2_CONV}/1d/rows", CODES_ROWS):
            val1 = measure_1d_l1_rho(root_a, "arepo", "simple-wave", n_a, refs_1d)
            if val1 is not None:
                arepo1_pts.append((n_a, val1))
                break
        val2 = measure_1d_l1_rho(f"{AREPO2_CONV}/1d/rows", "arepo2", "simple-wave", n_a, refs_1d)
        if val2 is not None:
            arepo2_pts.append((n_a, val2))

    if arepo1_pts:
        ax1.loglog([p[0] for p in arepo1_pts], [p[1] for p in arepo1_pts],
                   color=C_RED, ls="-.", marker="D", ms=5.6, lw=1.8, label="AREPO")
    if arepo2_pts:
        ax1.loglog([p[0] for p in arepo2_pts], [p[1] for p in arepo2_pts],
                   color=C_AREPO2, ls=":", marker="P", ms=6.2, lw=1.85,
                   markerfacecolor="none", mew=1.55, label="AREPO2")

    for root_s, ser, lbl, col, ls, mk in [
        (CODES_ROWS, "gizmo-mfm-gku", "GIZMO MFM", C_PURPLE, ":", "v"),
        (CODES_ROWS, "gizmo-mfv-gku", "GIZMO MFV", C_BROWN, "--", "p"),
        (OG3_ROWS, "opengadget3-wc4", "OpenGadget-3", C_CYAN, ":", "X"),
    ]:
        pts = []
        for n_i in ticks_1d:
            val = measure_1d_l1_rho(root_s, ser, "simple-wave", n_i, refs_1d)
            if val is not None:
                pts.append((n_i, val))
        if pts:
            ax1.loglog([p[0] for p in pts], [p[1] for p in pts],
                       color=col, ls=ls, marker=mk, ms=5.5, lw=1.75, label=lbl)

    ns_ref = np.array([256.0, 16384.0])
    ax1.loglog(ns_ref, 7.0e-5 * (ns_ref / ns_ref[0]) ** -2, color=C_GRAY, ls=":", lw=1.45)
    ax1.loglog(ns_ref, 1.2e-3 * (ns_ref / ns_ref[0]) ** -1, color="0.55", ls="--", lw=1.2)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ticks_1d)
    ax1.set_xticklabels([str(t) for t in ticks_1d])
    ax1.minorticks_off()
    ax1.set_ylim(5e-9, 1.5e-1)
    ax1.set_xlabel(r"Cells $N$")
    ax1.set_ylabel(r"Density error $L_1(\rho)$")
    decorate(ax1)
    ax1.minorticks_off()
    tag(ax1, "(a)", x=0.95, y=0.94, ha="right")
    legend(ax1, loc="lower left", fontsize=9.1, ncol=2, columnspacing=0.9,
           handlelength=1.55, labelspacing=0.25)

    vr = load_vortex_rows()
    nx = np.array([32, 64, 128, 256], int)
    d_luna = reference_file("luna/yee_vortex/yee_vortex_convergence.npz")
    pick = (d_luna["dim"] == 3) & (d_luna["limiter"] == 1) & (d_luna["vx"] == 0) & (d_luna["cfl"] == 0.8) & (d_luna["ic_quad"] == 8)
    order_l = np.argsort(d_luna["nx"][pick])
    ax2.loglog(d_luna["nx"][pick][order_l], d_luna["avg_rho_L1"][pick][order_l],
               color=C_BLUE, ls="-", marker="o", ms=6.0, lw=1.95, label="LUNA")

    ax2.loglog(nx, [vr["sta", int(n)][0] for n in nx],
               color=C_ORANGE, ls="--", marker="s", ms=6.0, lw=1.85, markerfacecolor="none", label="LUNA++ static")
    ax2.loglog(nx, [vr["mov", int(n)][0] for n in nx],
               color="#7f7f7f", ls="-.", marker="<", ms=5.8, lw=1.75, label="LUNA++ 1-flux naive")
    ax2.loglog(nx, [vr["tp", int(n)][0] for n in nx],
               color=C_GREEN, ls="-", marker="D", ms=6.0, lw=1.95, label="LUNA++ 2-pass Heun")
    ax2.loglog(nx, [vr["onep", int(n)][0] for n in nx],
               color="#111111", ls=":", marker="^", ms=6.6, lw=2.05, markerfacecolor="none", mew=1.75, label="LUNA++ 1-pass ALE")

    arepo_3d, arepo2_3d, mfm_3d, mfv_3d, og3_3d = [], [], [], [], []
    for n3 in (32, 64, 128):
        v1 = norm3d_vortex_avg_rho(f"{CODES_3D_OUT}/arepo_vortex_{n3}.npy", n3)
        if v1 is not None:
            arepo_3d.append((n3, v1))
        v2 = norm3d_vortex_avg_rho(f"{AREPO2_CONV}/3d/out/arepo2_vortex_{n3}.npy", n3)
        if v2 is not None:
            arepo2_3d.append((n3, v2))
        mfm_p = (f"{VORTEX3D_CLEAN_OUT}/gizmo-mfm-lat_vortex_{n3}.npy"
                 if os.path.isfile(f"{VORTEX3D_CLEAN_OUT}/gizmo-mfm-lat_vortex_{n3}.npy")
                 else f"{CODES_3D_OUT}/gizmo-mfm-gku-vc_vortex_{n3}.npy")
        vm = norm3d_vortex_avg_rho(mfm_p, n3)
        if vm is not None:
            mfm_3d.append((n3, vm))
        mfv_p = (f"{VORTEX3D_CLEAN_OUT}/gizmo-mfv-lat_vortex_{n3}.npy"
                 if os.path.isfile(f"{VORTEX3D_CLEAN_OUT}/gizmo-mfv-lat_vortex_{n3}.npy")
                 else f"{CODES_3D_OUT}/gizmo-mfv-gku-vc_vortex_{n3}.npy")
        vv = norm3d_vortex_avg_rho(mfv_p, n3)
        if vv is not None:
            mfv_3d.append((n3, vv))
        vo = norm3d_vortex_avg_rho(f"{VORTEX3D_CLEAN_OUT}/opengadget3-wc4_vortex_{n3}.npy", n3)
        if vo is not None:
            og3_3d.append((n3, vo))

    if arepo_3d:
        ax2.loglog([p[0] for p in arepo_3d], [p[1] for p in arepo_3d],
                   color=C_RED, ls="-.", marker="D", ms=5.6, lw=1.8, label="AREPO")
    if arepo2_3d:
        ax2.loglog([p[0] for p in arepo2_3d], [p[1] for p in arepo2_3d],
                   color=C_AREPO2, ls=":", marker="P", ms=6.2, lw=1.85,
                   markerfacecolor="none", mew=1.55, label="AREPO2")
    if mfm_3d:
        ax2.loglog([p[0] for p in mfm_3d], [p[1] for p in mfm_3d],
                   color=C_PURPLE, ls=":", marker="v", ms=5.6, lw=1.75, label="GIZMO MFM")
    if mfv_3d:
        ax2.loglog([p[0] for p in mfv_3d], [p[1] for p in mfv_3d],
                   color=C_BROWN, ls="--", marker="p", ms=5.6, lw=1.75, label="GIZMO MFV")
    if og3_3d:
        ax2.loglog([p[0] for p in og3_3d], [p[1] for p in og3_3d],
                   color=C_CYAN, ls=":", marker="X", ms=5.6, lw=1.75, label="OpenGadget-3")

    nx_ref = np.array([32.0, 256.0])
    ax2.loglog(nx_ref, 5.2e-3 * (nx_ref / 32.0) ** -2, color=C_GRAY, ls=":", lw=1.45, label=r"slope $-2$")
    ax2.loglog(nx_ref, 2.5e-3 * (nx_ref / 32.0) ** -1, color="0.55", ls="--", lw=1.2, label=r"slope $-1$")

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(nx)
    ax2.set_xticklabels([f"${n}^3$" for n in nx])
    ax2.minorticks_off()
    ax2.set_xlim(27, 300)
    ax2.set_ylim(5e-6, 1.5e-1)
    ax2.set_xlabel(r"Cells $N^3$")
    ax2.set_ylabel(r"Density error $L_1(\rho)$")
    decorate(ax2)
    ax2.minorticks_off()
    tag(ax2, "(b)", x=0.95, y=0.94, ha="right")
    h2, l2_lbl = ax2.get_legend_handles_labels()
    h2_map = dict(zip(l2_lbl, h2))
    want_b = [k for k in ("LUNA++ 1-pass ALE", "LUNA++ 2-pass Heun", "LUNA++ 1-flux naive",
                          r"slope $-2$", r"slope $-1$") if k in h2_map]
    legend(ax2, handles=[h2_map[k] for k in want_b], labels=want_b,
           loc="lower left", fontsize=9.6, handlelength=1.6, labelspacing=0.25)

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


def fig4_kh_growth():
    """Fig. 4: 1x3 2D moving-Voronoi Kelvin–Helmholtz instability (McNally et al. 2012)
    with dedicated colorbar column and set_box_aspect(1.0) so all 3 panels have identical box size:
    (a) 2048^2 LUNA++ moving-Voronoi density roll-up at t = 2.5;
    (b) zoomed billow at t = 1.5 showing sharp contact and Voronoi cell edges;
    (c) KH mode-amplitude growth curve M(t) across codes at 512^2 (LUNA++ moving & static, LUNA, AREPO,
        GIZMO MFM, GIZMO MFV, AthenaK PPMX, and Pencil 4096^2 reference)."""
    apply_style()
    fig = plt.figure(figsize=(20.4, 5.4))
    gs = fig.add_gridspec(1, 6, width_ratios=[1.0, 0.14, 1.0, 0.045, 0.30, 1.0], wspace=0.14)
    ax0 = fig.add_subplot(gs[0, 0])
    sp01 = fig.add_subplot(gs[0, 1])
    sp01.axis("off")
    ax1 = fig.add_subplot(gs[0, 2])
    cax = fig.add_subplot(gs[0, 3])
    ax_sp = fig.add_subplot(gs[0, 4])
    ax_sp.axis("off")
    ax2 = fig.add_subplot(gs[0, 5])

    for ax in (ax0, ax1, ax2):
        ax.set_box_aspect(1.0)

    rho_full = kh_reconstruct("moving", "2.5", 2048, m=1024)
    ax0.imshow(rho_full.T, origin="lower", extent=(0, 1, 0, 1), cmap="magma",
               vmin=0.9, vmax=2.1, aspect="auto")
    ax0.set_xlabel(r"Position $x$")
    ax0.set_ylabel(r"Position $y$")
    decorate(ax0)
    ax0.grid(False)
    tag(ax0, "(a)", x=0.04, y=0.94, color="white")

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
                     vmin=0.9, vmax=2.1, aspect="auto")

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

    # Panel (c): McNally et al. (2012) KH mode-amplitude growth M(t) across codes (512^2 + Pencil 4096^2 reference)
    t_ref, m_ref, _ = np.loadtxt(f"{REFS}/pencil/mcnally_kh/mcnally2012_fig4_Mref.txt", unpack=True)
    ax2.semilogy(t_ref, m_ref, color="0.15", lw=2.2, ls="-", label=r"Pencil ($4096^2$)", zorder=1.6)

    with np.load(f"{REFS}/athenak/mcnally_kh/a5_ppmx_rk4_4096.npz") as zak:
        ax2.semilogy(zak["N512_t"], zak["N512_M"], color=C_PINK, lw=1.7, ls="-", label=r"AthenaK ($512^2$)", zorder=2.1)

    with np.load(f"{KH_FIELDS}/luna_512.npz") as zlu:
        t_lu = np.linspace(0.0, 1.5, len(zlu["M"]))
        ax2.semilogy(t_lu, zlu["M"], color=C_BLUE, lw=1.7, ls="-", label=r"LUNA ($512^2$)", zorder=2.3)

    code_series_512 = [
        (f"{KH_SUITE_SERIES}/gizmo-mfv-gku_512.txt", r"GIZMO MFV ($512^2$)", C_BROWN, "--", 1.65, 2.0),
        (f"{KH_SUITE_SERIES}/gizmo-mfm-gku_512.txt", r"GIZMO MFM ($512^2$)", C_PURPLE, ":", 1.85, 2.1),
        (f"{KH_SUITE_SERIES}/arepo_512.txt", r"AREPO ($512^2$)", C_RED, "-.", 1.75, 2.5),
        (f"{KH_LCPP_SERIES}/static_512.txt", r"LUNA++ static ($512^2$)", C_ORANGE, "--", 1.8, 2.7),
        (f"{KH_LCPP_SERIES}/moving_512.txt", r"LUNA++ moving ($512^2$)", C_GREEN, "-", 2.05, 3.0),
    ]
    for p_txt, lbl, col, ls, lw, zo in code_series_512:
        arr = np.loadtxt(p_txt)
        ax2.semilogy(arr[:, 0], arr[:, 1], color=col, ls=ls, lw=lw, label=lbl, zorder=zo)

    ax2.set_xlim(0.0, 1.5)
    ax2.set_ylim(7.0e-3, 0.22)
    ax2.set_xlabel(r"Time $t$")
    ax2.set_ylabel(r"KH mode amplitude $M(t)$")
    decorate(ax2)
    tag(ax2, "(c)", x=0.04, y=0.94)
    h_kh, l_kh = ax2.get_legend_handles_labels()
    h_km = dict(zip(l_kh, h_kh))
    ord_kh = [k for k in (
        r"LUNA++ moving ($512^2$)",
        r"LUNA++ static ($512^2$)",
        r"LUNA ($512^2$)",
        r"AREPO ($512^2$)",
        r"AthenaK ($512^2$)",
        r"GIZMO MFM ($512^2$)",
        r"GIZMO MFV ($512^2$)",
        r"Pencil ($4096^2$)",
    ) if k in h_km]
    legend(ax2, handles=[h_km[k] for k in ord_kh], labels=ord_kh,
           loc="lower right", fontsize=9.6, labelspacing=0.22, handlelength=1.6)

    # Sync colorbar height strictly to ax1's bounding box
    fig.canvas.draw()
    p1 = ax1.get_position()
    pc_pos = cax.get_position()
    cax.set_position([p1.x1 + 0.008, p1.y0, pc_pos.width, p1.height])
    cb = fig.colorbar(im1, cax=cax)
    cb.set_label(r"Density $\rho$")

    save_both(fig, "fig4_kh_growth", tight=True)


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
    U = np.asarray(z["U"], float)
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
    """Fig. 5: 1x4 single-row page-wide 3D moving-Voronoi Sedov–Taylor blast wave at 256^3 (t = 10^4 yr)
    with dedicated colorbar column and set_box_aspect(1.0) so all 4 panels have identical frame height & width:
    (a) exact z = 25 pc planar Voronoi cross-section across the blast shell (LUNA++ 1-pass ALE, 256^3);
    (b) spherically binned radial number density n(r);
    (c) spherically binned radial velocity v_r(r);
    (d) spherically binned radial pressure P(r)."""
    apply_style()
    fig = plt.figure(figsize=(26.0, 5.3))
    gs = fig.add_gridspec(1, 8, width_ratios=[1.0, 0.045, 0.32, 1.0, 0.20, 1.0, 0.22, 1.0], wspace=0.12)
    ax0 = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1])
    ax_sp = fig.add_subplot(gs[0, 2])
    ax_sp.axis("off")
    ax_n = fig.add_subplot(gs[0, 3])
    sp_nv = fig.add_subplot(gs[0, 4])
    sp_nv.axis("off")
    ax_v = fig.add_subplot(gs[0, 5])
    sp_vP = fig.add_subplot(gs[0, 6])
    sp_vP.axis("off")
    ax_P = fig.add_subplot(gs[0, 7])

    for ax in (ax0, ax_n, ax_v, ax_P):
        ax.set_box_aspect(1.0)

    p1 = load_sedov_hdf5(SEDOV_P1_256)
    p2 = load_sedov_hdf5(SEDOV_P2_256)
    ps = load_sedov_hdf5(SEDOV_STA_256)
    pl = load_sedov_luna_npz(SEDOV_LUNA_256)
    t = p1[5]

    win = ((24.0, 41.0), (16.5, 33.5))
    polys, cols = sedov_plane_polygons(p1[0], p1[2], win, z_pc=25.0, pad=2.0)
    norm = matplotlib.colors.LogNorm(vmin=3e-3, vmax=4.5)
    pc = PolyCollection(polys, array=cols, cmap="magma", norm=norm,
                        edgecolors=(1.0, 1.0, 1.0, 0.22), linewidths=0.22, rasterized=True)
    ax0.add_collection(pc)
    ax0.set_xlim(*win[0])
    ax0.set_ylim(*win[1])
    ax0.set_xlabel(r"$x$ [pc]")
    ax0.set_ylabel(r"$y$ [pc]")
    decorate(ax0)
    ax0.grid(False)
    tag(ax0, "(a)", x=0.04, y=0.94, color="white")

    rho0, e0 = MP / UNIT_RHO, 1e51 / (1e10 * MSUN * 1e10)
    r_fine = np.linspace(0.05, 22.0, 3000) * PC / KPC
    rho_ex, u_ex, P_ex, R_s = exact_sedov.solution(r_fine, t, e0, rho0, 5.0 / 3.0)
    rf_pc = r_fine * KPC / PC
    Rs_pc = R_s * KPC / PC
    inside = rf_pc <= 21.5

    ax_n.semilogy(rf_pc[inside], np.maximum(rho_ex[inside] * UNIT_RHO / MP, 1e-6),
                  color="0.15", lw=2.0, ls="-", label="Sedov–Taylor")
    ax_v.plot(rf_pc[inside], u_ex[inside],
              color="0.15", lw=2.0, ls="-", label="Sedov–Taylor")
    ax_P.semilogy(rf_pc[inside], np.maximum(P_ex[inside] * UNIT_P, 1e-20),
                  color="0.15", lw=2.0, ls="-", label="Sedov–Taylor")

    series = [
        (pl, "LUNA", C_BLUE, "-", 1.7),
        (ps, "LUNA++ static", C_ORANGE, "--", 1.7),
        (p2, "LUNA++ 2-pass Heun", C_RED, "-.", 1.8),
        (p1, "LUNA++ 1-pass ALE", C_GREEN, "-", 2.0),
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
    legend(ax_n, handles=[h_sed[4], h_sed[3], h_sed[2]], labels=[l_sed[4], l_sed[3], l_sed[2]],
           loc="lower right", fontsize=10.6)

    ax_v.set_ylim(-20.0, 560.0)
    ax_v.set_ylabel(r"Radial velocity $v_r$ [km s$^{-1}$]")

    ax_P.set_ylim(2e-13, 3e-8)
    ax_P.set_ylabel(r"Pressure $P$ [erg cm$^{-3}$]")
    legend(ax_P, handles=[h_sed[1], h_sed[0]], labels=[l_sed[1], l_sed[0]],
           loc="lower left", fontsize=10.6)

    fig.canvas.draw()
    p0 = ax0.get_position()
    pc_pos = cax.get_position()
    cax.set_position([p0.x1 + 0.006, p0.y0, pc_pos.width, p0.height])
    cb = fig.colorbar(pc, cax=cax)
    cb.set_label(r"Number density $n$ [cm$^{-3}$]")

    save_both(fig, "fig5_sedov_3d", tight=True)


def parse_dims_side(dim):
    path = sorted(glob.glob(f"{DIMS_LOGS}/dims-{dim}-*.out"))[-1]
    ours, luna_d = {}, defaultdict(list)
    for block in re.split(r"^== ", open(path).read(), flags=re.M)[1:]:
        head = block.split("\n")[0].split()
        side = int(head[1])
        if head[0] == "luna":
            perf = [float(x) for x in re.findall(r"perf = ([\d.]+) Mcells", block)]
            if perf:
                luna_d[side].append(statistics.median(perf))
            continue
        if head[0] != "ours":
            continue
        mode = "static" if head[2] == "static" else head[2]
        whole = re.search(r"^ours: .*?M_cell_updates_per_s=([\d.]+)", block, re.M)
        if whole:
            ours[side, mode] = float(whole[1])
    return ours, {s: statistics.median(v) for s, v in luna_d.items()}


def fig6_roofline_scaling():
    """Fig. 6: 3x2 (3 columns x 2 rows) page-wide NVIDIA A100-SXM4-40GB aggregate cell updates/s,
    memory & derivative scaling across 1D, 2D, and 3D in Gcell updates/s (10^9 cell updates per second)
    with STRICT power-of-two ticks (N, N^2, N^3) on EVERY panel:
    (a) 1D aggregate cell updates [Gcell updates/s] vs Cells N (256..65536);
    (b) 2D aggregate cell updates [Gcell updates/s] vs Cells N^2 (256^2..4096^2);
    (c) 3D aggregate cell updates [Gcell updates/s] vs Cells N^3 (32^3..512^3);
    (d) 3D peak GPU memory [GB] vs Cells N^3 (32^3..512^3);
    (e) 2D LUNA++ moving-Voronoi forward / tangent (JVP) / adjoint (VJP) [Gcell updates/s] vs Cells N^2 (64^2..2048^2);
    (f) 3D LUNA++ moving-Voronoi forward / tangent (JVP) / adjoint (VJP) [Gcell updates/s] vs Cells N^3 (16^3..64^3)."""
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(FIGSIZE[0] * 3, FIGSIZE[1] * 2), layout="constrained")

    ylabel_gcell = "Aggregate cell updates [Gcell updates/s]"

    # --- (a) 1D aggregate cell updates/s vs power-of-two Cells N (256..65536) ---
    ax_1d = axes[0, 0]
    lad_all = json.load(open(LADDER_JSON))
    g1_by_ser = defaultdict(dict)
    for r in lad_all:
        if r["problem"] == "toro-1" and r.get("reached", 1) and 256 <= int(r["N"]) <= 65536:
            n_i = int(r["N"])
            if (n_i & (n_i - 1)) == 0:
                g1_by_ser[r["series"]][n_i] = n_i * int(r["steps"]) / float(r["wall_s"]) / 1e9
    for ser, lbl, col, ls, mk, mfc in [
        ("luna-mc", "LUNA", C_BLUE, "-", "o", C_BLUE),
        ("static", "LUNA++ static", C_ORANGE, "--", "s", "none"),
        ("moving", "LUNA++ moving", C_GREEN, "-", "^", C_GREEN),
    ]:
        ns_s = sorted(g1_by_ser[ser])
        ax_1d.loglog(ns_s, [g1_by_ser[ser][s] for s in ns_s],
                     color=col, ls=ls, marker=mk, ms=5.8, lw=2.0, markerfacecolor=mfc, label=lbl)

    ax_1d.set_xscale("log", base=2)
    shown_1d = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
    ax_1d.set_xticks(shown_1d)
    ax_1d.set_xticklabels(["256", "512", "1024", "2048", "4096", "8192", "16384", "32768", "65536"], fontsize=9.5)
    ax_1d.minorticks_off()
    ax_1d.set_ylim(5e-4, 3.0)
    ax_1d.set_xlabel(r"1D cells $N$")
    ax_1d.set_ylabel(ylabel_gcell)
    decorate(ax_1d)
    ax_1d.minorticks_off()
    tag(ax_1d, "(a)", x=0.04, y=0.94)
    legend(ax_1d, loc="lower right", fontsize=11)

    # --- (b) 2D aggregate cell updates/s vs pure powers of two N^2 (256^2..4096^2) ---
    ax_2d = axes[0, 1]
    o2, l2 = parse_dims_side(2)
    ticks_2d = [256, 512, 1024, 2048, 4096]
    s2_l = [s for s in ticks_2d if s in l2]
    s2_s = [s for s in ticks_2d if (s, "static") in o2]
    s2_1p = [s for s in ticks_2d if (s, "one-pass") in o2]
    s2_2p = [s for s in ticks_2d if (s, "two-pass") in o2]

    ax_2d.loglog(s2_l, [l2[s] * 1e-3 for s in s2_l], color=C_BLUE, ls="-", marker="o", ms=5.8, lw=2.0, label="LUNA")
    ax_2d.loglog(s2_s, [o2[s, "static"] * 1e-3 for s in s2_s], color=C_ORANGE, ls="--", marker="s", ms=5.8, lw=2.0,
                 markerfacecolor="none", label="LUNA++ static")
    ax_2d.loglog(s2_1p, [o2[s, "one-pass"] * 1e-3 for s in s2_1p], color=C_GREEN, ls="-", marker="D", ms=5.8, lw=2.0,
                 label="LUNA++ 1-pass ALE")
    ax_2d.loglog(s2_2p, [o2[s, "two-pass"] * 1e-3 for s in s2_2p], color=C_GREEN, ls="--", marker="D", ms=5.8, lw=1.9,
                 markerfacecolor="none", label="LUNA++ 2-pass Heun")

    ax_2d.set_xscale("log", base=2)
    ax_2d.set_xticks(ticks_2d)
    ax_2d.set_xticklabels([f"${s}^2$" for s in ticks_2d])
    ax_2d.minorticks_off()
    ax_2d.set_ylim(0.05, 3.0)
    ax_2d.set_xlabel(r"2D cells $N^2$")
    ax_2d.set_ylabel(ylabel_gcell)
    decorate(ax_2d)
    ax_2d.minorticks_off()
    tag(ax_2d, "(b)", x=0.04, y=0.94)
    legend(ax_2d, loc="lower right", fontsize=10.8)

    # --- (c) & (d) 3D aggregate cell updates/s & peak GPU memory vs pure powers of two N^3 (32^3..512^3) ---
    scan = defaultdict(dict)
    for row in csv.DictReader(open(SCAN_1GPU)):
        sz = int(row["size"])
        if (sz & (sz - 1)) != 0:
            continue
        gps = float(row["gps"]) if row["gps"] and float(row["gps"]) > 0 else None
        gb = float(row["gb"]) if row["gb"] and float(row["gb"]) > 0 else None
        scan[row["mode"], row["precision"]][sz] = (gps, gb)

    ax_3d, ax_mem = axes[0, 2], axes[1, 0]
    curves_3d = [
        (("grid", "FP64"), "fixed-grid CUDA", C_RED, "-", "o", C_RED),
        (("luna", "FP64"), "LUNA", C_BLUE, "-", "s", C_BLUE),
        (("static", "grad16"), "LUNA++ static", C_ORANGE, "--", "^", "none"),
        (("moving1p", "grad16"), "LUNA++ 1-pass ALE", C_GREEN, "-", "D", C_GREEN),
        (("moving", "grad16"), "LUNA++ 2-pass Heun", C_GREEN, "--", "D", "none"),
    ]
    for key_s, lbl, col, ls, mk, mfc in curves_3d:
        d_s = scan[key_s]
        have_t = sorted(s for s in d_s if d_s[s][0] is not None)
        have_m = sorted(s for s in d_s if d_s[s][1] is not None)
        if have_t:
            ax_3d.loglog(have_t, [d_s[s][0] for s in have_t],
                         color=col, ls=ls, marker=mk, ms=5.8, lw=2.0, markerfacecolor=mfc, label=lbl)
        if have_m:
            ax_mem.loglog(have_m, [d_s[s][1] for s in have_m],
                          color=col, ls=ls, marker=mk, ms=5.8, lw=2.0, markerfacecolor=mfc, label=lbl)

    ticks_3d = [32, 64, 128, 256, 512]
    for ax in (ax_3d, ax_mem):
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks_3d)
        ax.set_xticklabels([f"${s}^3$" for s in ticks_3d])
        ax.minorticks_off()
        ax.set_xlabel(r"3D cells $N^3$")
        decorate(ax)
        ax.minorticks_off()

    ax_3d.set_ylabel(ylabel_gcell)
    ax_3d.set_ylim(0.015, 5.0)
    tag(ax_3d, "(c)", x=0.04, y=0.94)
    h3, l3 = ax_3d.get_legend_handles_labels()
    legend(ax_3d, handles=[h3[0], h3[1], h3[2]], labels=[l3[0], l3[1], l3[2]],
           loc="lower right", fontsize=10.8)

    ax_mem.axhline(42.4, color=C_GRAY, ls=":", lw=1.4, label="A100 40 GiB")
    ax_mem.set_ylabel("Peak GPU memory [GB]")
    ax_mem.set_ylim(0.004, 80.0)
    tag(ax_mem, "(d)", x=0.04, y=0.94)
    hm, lm = ax_mem.get_legend_handles_labels()
    legend(ax_mem, handles=[hm[3], hm[4], hm[5]], labels=[lm[3], lm[4], lm[5]],
           loc="lower right", fontsize=10.8)

    # --- (e) 2D LUNA++ moving-Voronoi Forward / Tangent (JVP) / Adjoint (VJP) [Gcell updates/s] vs Cells N^2 ---
    ax_d2 = axes[1, 1]
    pts_2d = []
    for npz_p in ("/ptmp/uli/luna-cpp-paper/runs/kh_twin_cpp_moving_64_cic.npz",
                  "/ptmp/uli/luna-cpp-paper/runs/kh_twin_cpp_moving_128_cic.npz",
                  "/ptmp/uli/luna-cpp-paper/runs/kh_twin_cpp_moving_256.npz"):
        if os.path.isfile(npz_p):
            dz = np.load(npz_p)
            st = int(dz["steps"])
            side = int(dz["n"])
            nc = side ** 2
            pts_2d.append((side,
                           nc / (float(np.median(dz["ms_forward"])) / st) / 1e6,
                           nc / (float(np.median(dz["ms_tangent"])) / st) / 1e6,
                           nc / (float(np.median(dz["ms_adjoint"])) / st) / 1e6))
    pts_2d.extend([
        (1024, 1048576 / 3.793 / 1e6, 1048576 / 9.249 / 1e6, 1048576 / 17.670 / 1e6),
        (2048, 4194304 / 14.047 / 1e6, 4194304 / 35.207 / 1e6, 4194304 / 67.609 / 1e6),
    ])
    pts_2d.sort(key=lambda x: x[0])

    s2_d = [p[0] for p in pts_2d]
    ax_d2.loglog(s2_d, [p[1] for p in pts_2d], color=C_BLUE, ls="-", marker="o", ms=5.8, lw=2.0, label="LUNA++ forward")
    ax_d2.loglog(s2_d, [p[2] for p in pts_2d], color=C_ORANGE, ls="--", marker="s", ms=5.8, lw=2.0,
                 markerfacecolor="none", label="LUNA++ tangent (JVP)")
    ax_d2.loglog(s2_d, [p[3] for p in pts_2d], color=C_GREEN, ls="-", marker="^", ms=6.0, lw=2.0, label="LUNA++ adjoint (VJP)")

    ax_d2.set_xscale("log", base=2)
    ticks_d2 = [64, 128, 256, 512, 1024, 2048]
    ax_d2.set_xticks(ticks_d2)
    ax_d2.set_xticklabels([f"${s}^2$" for s in ticks_d2])
    ax_d2.minorticks_off()
    ax_d2.set_ylim(2e-3, 0.5)
    ax_d2.set_xlabel(r"2D moving cells $N^2$")
    ax_d2.set_ylabel(ylabel_gcell)
    decorate(ax_d2)
    ax_d2.minorticks_off()
    tag(ax_d2, "(e)", x=0.04, y=0.94)
    legend(ax_d2, loc="lower right", fontsize=10.8)

    # --- (f) 3D LUNA++ moving-Voronoi Forward / Tangent (JVP) / Adjoint (VJP) [Gcell updates/s] vs Cells N^3 ---
    ax_d3 = axes[1, 2]
    pts_3d_mov = []
    for npz_p in ("/ptmp/uli/luna-cpp-paper/runs/fli_moving_16_sanity.npz",
                  "/ptmp/uli/luna-cpp-paper/runs/fli_cpp_moving_32.npz",
                  "/ptmp/uli/luna-cpp-paper/runs/fli_cpp_moving_64.npz"):
        if os.path.isfile(npz_p):
            dz = np.load(npz_p)
            st = int(dz["steps"])
            side = int(dz["n"])
            nc = side ** 3
            pts_3d_mov.append((side,
                               nc / (float(np.median(dz["ms_forward"])) / st) / 1e6,
                               nc / (float(dz["ms_tangent"]) / st) / 1e6,
                               nc / (float(np.median(dz["ms_adjoint"])) / st) / 1e6))
    pts_3d_mov.sort(key=lambda x: x[0])

    s3_d = [p[0] for p in pts_3d_mov]
    ax_d3.loglog(s3_d, [p[1] for p in pts_3d_mov], color=C_BLUE, ls="-", marker="o", ms=6.0, lw=2.0, label="LUNA++ forward")
    ax_d3.loglog(s3_d, [p[2] for p in pts_3d_mov], color=C_ORANGE, ls="--", marker="s", ms=6.0, lw=2.0,
                 markerfacecolor="none", label="LUNA++ tangent (JVP)")
    ax_d3.loglog(s3_d, [p[3] for p in pts_3d_mov], color=C_GREEN, ls="-", marker="^", ms=6.2, lw=2.0, label="LUNA++ adjoint (VJP)")

    ax_d3.set_xscale("log", base=2)
    ticks_d3 = [16, 32, 64]
    ax_d3.set_xticks(ticks_d3)
    ax_d3.set_xticklabels([f"${s}^3$" for s in ticks_d3])
    ax_d3.minorticks_off()
    ax_d3.set_xlim(13, 80)
    ax_d3.set_ylim(2.5e-4, 0.045)
    ax_d3.set_xlabel(r"3D moving cells $N^3$")
    ax_d3.set_ylabel(ylabel_gcell)
    decorate(ax_d3)
    ax_d3.minorticks_off()
    tag(ax_d3, "(f)", x=0.04, y=0.94)
    legend(ax_d3, loc="lower right", fontsize=10.8)

    save_both(fig, "fig6_roofline_scaling")


def fig7_autodiff_kh_twin():
    """Fig. 7: 1x3 2D LUNA++ moving-Voronoi KH seed inversion (delegates to scripts/examples/plot_fig7_kh_moving.py)."""
    script = os.path.join(HERE, "examples", "plot_fig7_kh_moving.py")
    cm = "/ptmp/uli/luna-cpp-paper/runs/kh_twin_cpp_moving_64_cic.npz"
    cs = "/ptmp/uli/luna-cpp-paper/runs/kh_twin_cpp_static_256.npz"
    lu = "/ptmp/uli/luna-cpp-adx/runs/kh_twin/kh_twin_luna_256.npz"
    out_p = os.path.join(OUT, "fig7_autodiff_kh_twin")
    rc = subprocess.call([sys.executable, script, cm, cs, lu, out_p])
    if rc != 0:
        raise RuntimeError(f"plot_fig7_kh_moving.py exited with {rc}")


def fig8_autodiff_field_inference():
    """Fig. 8: 1x4 3D supersonic field-level inference (delegates to scripts/examples/plot_fig8_field_inference_moving.py)."""
    script = os.path.join(HERE, "examples", "plot_fig8_field_inference_moving.py")
    m32 = "/ptmp/uli/luna-cpp-paper/runs/fli_cpp_moving_32.npz"
    m64 = "/ptmp/uli/luna-cpp-paper/runs/fli_cpp_moving_64.npz"
    s64 = "/ptmp/uli/luna-cpp-paper/runs/fli_cpp_static_64.npz"
    s32 = "/ptmp/uli/luna-cpp-paper/runs/fli_cpp_static_32.npz"
    out_p = os.path.join(OUT, "fig8_autodiff_field_inference")
    rc = subprocess.call([sys.executable, script, m32, m64, s64, out_p, s32])
    if rc != 0:
        raise RuntimeError(f"plot_fig8_field_inference_moving.py exited with {rc}")


ALL_FUNCS = {
    "1": fig1_multicode_shocks,
    "2": fig2_titarev_toro_leblanc,
    "3": fig3_moving_convergence,
    "4": fig4_kh_growth,
    "5": fig5_sedov_3d,
    "6": fig6_roofline_scaling,
    "7": fig7_autodiff_kh_twin,
    "8": fig8_autodiff_field_inference,
}


if __name__ == "__main__":
    targets = sys.argv[1:] or list(ALL_FUNCS.keys())
    for k in targets:
        ALL_FUNCS[k]()
