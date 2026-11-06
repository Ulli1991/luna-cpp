"""The two figures of research_notes/roofline_2026-11-05.md, from the outputs of scripts/roofline_a100.sh and roofline_table.py.

    python scripts/roofline_figures.py <roofline.json> <scale log> <clock:peak log,...> [luna.json]

Style: figstyle.py (LUNA's) unchanged, next to this script. LUNA_CPP_FIGURES: output directory, default docs/figures.
"""
import json
import os
import re
import statistics
import sys
from collections import defaultdict

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import FIGSIZE, apply_style, decorate, legend  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("LUNA_CPP_FIGURES", os.path.join(HERE, "..", "docs", "figures"))
BLUE, RED, GREEN, GREY = "#1f4e8c", "#c8452d", "#2b8a4e", "#777777"
apply_style()


def peak(log):
    text = open(log).read()
    return dict(F=float(re.search(r"op=roof::fma .*?GFLOP_per_s=([\d.]+)", text)[1]),
                B=float(re.search(r"kernel=triad .*?TB_per_s=([\d.]+)", text)[1]))


def scale(log):
    """Medians by side: ours {(side, mesh): dict}, LUNA {side: [median of the perf lines of each round]}."""
    text = open(log).read()
    ours, luna = defaultdict(list), defaultdict(list)
    memory = {}
    for block in re.split(r"^== ", text, flags=re.M)[1:]:
        head = block.split("\n")[0].split()
        if head[0] == "ours":
            mesh = "static" if head[2] == "static" else head[3].split("=")[1]
            line = lambda start: next(l for l in block.split("\n") if l.startswith(start))  # noqa: E731
            th = dict(re.findall(r"(\w+)=([\d.e+-]+)", line("throughput")))
            ph = dict(re.findall(r"(\w+)=([\d.e+-]+)", line("phases")))
            n = int(re.search(r"mesh: n=(\d+)", block)[1])
            faces = int(re.search(r"faces=(\d+)", block)[1])
            mem = re.search(r"peak_MB=([\d.]+).*gpu_used_MB=([\d.]+)", line("memory: phase=steps"))
            ours[int(head[1]), mesh].append(dict(
                n=n, faces=faces, hydro=float(th["hydro"]), step=float(th["step"]),
                mesh=n / (float(ph["mesh"]) + float(ph["cells"]) + float(ph["drift"]) or 1) * 1e-3 if mesh != "static" else 0,
                faces_G=float(th["hydro_G_face_updates_per_s"]), views_MB=float(mem[1]), gpu_MB=float(mem[2])))
        elif head[0] == "luna":
            perf = [float(x) for x in re.findall(r"perf = ([\d.]+) Mcells", block)]
            if perf:
                luna[int(head[1])].append(statistics.median(perf))
                memory[int(head[1])] = 1e3 * float(re.findall(r"mem = ([\d.]+) GB", block)[-1])
    table = {k: {f: statistics.median(r[f] for r in rows) for f in rows[0]} for k, rows in ours.items()}
    return table, dict(luna), memory


LABELS = {"gradients sweep": "gradients", "fluxes": "fluxes", "fluxes pass 1": "flux 1", "fluxes pass 2": "flux 2", "update": "update",
          "update pass 1": "update", "update pass 2": "update 2", "face step": "face step", "mesh tet_mesh::faces": "mesh faces",
          "mesh faces": "mesh faces", "mesh CellSumsWarp": "cell sums", "mesh number_faces": "numbering", "mesh repair": "repair",
          "mesh move_screened": "screen", "mesh CellSortWarp": "cell sort"}


def fig_roofline(data, roofs, luna):
    fig, axes = plt.subplots(1, 2, figsize=(2.15 * FIGSIZE[0], FIGSIZE[1] * 1.2), sharey=True)
    for ax, side in zip(axes, (128, 256)):
        ai = np.logspace(-2, 2, 200)
        B = max(r["B"] for r in roofs.values())
        for clock, roof in sorted(roofs.items()):
            F = roof["F"]
            ax.plot(ai, np.minimum(F, ai * B * 1e3), color="black", lw=1.5 if clock == max(roofs) else 0.9, ls="-" if clock == max(roofs) else (0, (4, 2)),
                    label=f"{clock} MHz: {F / 1e3:.2f} TFLOP/s, {B:.2f} TB/s")
        ax.plot(ai, ai * 1555, color=GREY, lw=0.9, ls=(0, (1, 1.6)), label="HBM2 nominal 1.555 TB/s")
        points = []
        for mesh, color, marker, name in (("static", RED, "s", "static"), ("two", GREEN, "^", "moving, two passes")):
            run = data[f"{side}_{mesh}"]
            total = sum(d["t_ns"] for d in run["kernels"].values())
            flops = sum(d["flops"] for d in run["kernels"].values())
            dram = sum(d["dram"] for d in run["kernels"].values())
            ax.loglog(flops / dram, flops / total, marker="*", ms=15, mfc=color, mec="black", mew=0.6, ls="none", zorder=4, label=f"whole step, {name}")
            drawn = False
            for kernel, d in run["kernels"].items():
                if d["t_ns"] < 0.015 * total or kernel not in LABELS or d["ai"] < 0.01 or d["GFLOP"] < 1:
                    continue
                ax.loglog(d["ai"], d["GFLOP"], marker=marker, ms=8, mfc=color, mec="white", mew=0.6, ls="none", label=name if not drawn else None, zorder=3)
                drawn = True
                if d["ai"] > 0.5:
                    points.append((d["GFLOP"], d["ai"], LABELS[kernel], color))
                elif mesh == "static":
                    ax.annotate("update", (d["ai"], d["GFLOP"]), xytext=(8, 2), textcoords="offset points", fontsize=10)
        if side == 128 and luna:
            ax.loglog(luna["ai"], luna["GFLOP"], marker="D", ms=8, mfc=BLUE, mec="white", mew=0.6, ls="none", label="LUNA faces kernel", zorder=3)
            ax.annotate("LUNA faces", (luna["ai"], luna["GFLOP"]), xytext=(11, 1), textcoords="offset points", fontsize=10)
        # The cluster's labels in a column right of it, each with its leader.
        points.sort()
        ys = np.logspace(np.log10(240), np.log10(4800), len(points))
        for (y, x, text, color), label_y in zip(points, ys):
            ax.annotate(text, (x, y), xytext=(9.0, label_y), textcoords="data", fontsize=10, va="center",
                        arrowprops=dict(arrowstyle="-", color=color, lw=0.7, shrinkA=2, shrinkB=4, relpos=(0, 0.5)))
        ax.set_xlim(0.02, 80)
        ax.set_ylim(30, 15000)
        ax.set_xlabel("FP64 flop per DRAM byte")
        decorate(ax)
        ax.text(0.04, 0.95, f"${side}^3$", transform=ax.transAxes, va="top")
    axes[0].set_ylabel("FP64 GFLOP/s")
    legend(axes[1], loc="lower right", fontsize=9.5)
    save(fig, "roofline")


def fig_scaling(ours, luna, memory, l2_cells=None):
    fig, (top, low) = plt.subplots(2, 1, figsize=(FIGSIZE[0] * 1.15, FIGSIZE[1] * 1.45), sharex=True, gridspec_kw=dict(height_ratios=(3, 1.25), hspace=0.06))
    sides = sorted({k[0] for k in ours})
    x = [ours[s, "static"]["n"] for s in sides]
    top.set_xticks([s ** 3 for s in sides], [f"${s}^3$" for s in sides])
    top.tick_params(axis="x", which="minor", bottom=False, top=False)
    top.loglog(x, [ours[s, "static"]["hydro"] / 1e3 for s in sides], color=RED, marker="s", ms=6, label="hydro, static")
    top.loglog(x, [ours[s, "two-pass"]["hydro"] / 1e3 for s in sides], color=GREEN, marker="^", ms=7, ls=(0, (4, 2)), label="hydro, two passes")
    top.loglog(x, [ours[s, "two-pass"]["mesh"] / 1e3 for s in sides], color=GREY, marker="v", ms=6, label="mesh only")
    top.loglog(x, [ours[s, "one-pass"]["step"] / 1e3 for s in sides], color=BLUE, marker="o", ms=5, ls=(0, (4, 2)), label="whole moving step, one pass")
    top.loglog(x, [ours[s, "two-pass"]["step"] / 1e3 for s in sides], color=GREEN, marker="D", ms=5, label="whole moving step, two passes")
    lx = [s ** 3 for s in sorted(luna)]
    top.loglog(lx, [statistics.median(luna[s]) / 1e3 for s in sorted(luna)], color="black", marker="o", ms=5, label="LUNA (MC, Pallas), median")
    fast = [max(luna[s]) / 1e3 for s in sorted(luna)]
    top.loglog(lx, fast, color="black", ls="none", marker="_", ms=9)
    top.set_ylabel("G cell updates/s")
    top.text(0.03, 0.95, "1 cell update = 7.95 face updates", transform=top.transAxes, va="top", fontsize=10.5)
    # From the DRAM bytes per cell by size (notes): all in L2 at 24^3, all in DRAM at 48^3.
    for ax in (top, low):
        ax.axvspan(24 ** 3, 48 ** 3, color="0.90", lw=0, zorder=0)
    top.text(32 ** 3, 0.24, "L2 to DRAM", ha="center", fontsize=10.5)
    decorate(top)
    legend(top, loc="lower right", fontsize=10.5, ncol=1)
    low.loglog(x, [ours[s, "two-pass"]["gpu_MB"] / 1e3 for s in sides], color=GREEN, marker="D", ms=5, label="ours, two passes, GPU in use")
    low.loglog(x, [ours[s, "two-pass"]["views_MB"] / 1e3 for s in sides], color=GREEN, marker="D", ms=5, ls=(0, (4, 2)), mfc="white", label="ours, Kokkos views")
    shown = [s for s in sorted(luna) if memory[s] >= 10]  # LUNA prints two decimals of a GB
    low.loglog([s ** 3 for s in shown], [memory[s] / 1e3 for s in shown], color="black", marker="o", ms=4, label="LUNA, reported")
    low.axhline(42.4, color=GREY, lw=0.9, ls=(0, (1, 1.6)))
    low.set_ylabel("peak GB")
    low.set_xlabel("cells")
    low.set_xticks([s ** 3 for s in sides], [f"${s}^3$" for s in sides])
    low.tick_params(axis="x", which="minor", bottom=False, top=False)
    decorate(low)
    low.set_ylim(0.004, 4000)
    legend(low, loc="upper left", fontsize=9.5, ncol=3, columnspacing=0.9, handlelength=1.5, borderaxespad=0.2)
    save(fig, "throughput_scaling")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/{name}.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(path)


def main():
    data = json.load(open(sys.argv[1]))
    roofs = {}
    for log in sys.argv[3].split(","):
        clock, path = log.split(":")
        roofs[int(clock)] = peak(path)
    luna = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else None
    ours, curve, memory = scale(sys.argv[2])
    print("| side | hydro static | M face/s | hydro one | hydro two | mesh | step one | step two | LUNA rounds | GPU GB two | views GB | LUNA GB |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in sorted({k[0] for k in ours}):
        a, b, c = ours[s, "static"], ours[s, "one-pass"], ours[s, "two-pass"]
        print(f"| {s} | {a['hydro']:.1f} | {a['faces_G'] * 1e3:.0f} | {b['hydro']:.1f} | {c['hydro']:.1f} | {c['mesh']:.1f} | {b['step']:.1f} | {c['step']:.1f} | "
              f"{' '.join(f'{x:.0f}' for x in curve[s])} | {c['gpu_MB'] / 1e3:.2f} | {c['views_MB'] / 1e3:.3f} | {f'{memory[s]:.0f} MB' if memory[s] >= 10 else 'under 10 MB'} |")
    fig_roofline(data, roofs, luna)
    fig_scaling(ours, curve, memory)


main()
