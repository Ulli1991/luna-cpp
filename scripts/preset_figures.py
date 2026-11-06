"""Precision presets on one A100: throughput against cells and the kernel roofline with FP32 counted, from `ladder` and `presetroof` of scripts/profile_a100.sh.

    python scripts/preset_figures.py <ladder log> <presetroof log> <runs> <presetroof job> <side>

Flops by width: 2 FMA + add + mul of each. Roof of a mix: the FP64 and FP32 flops take time f64 / F64 + f32 / F32 at the peaks of roof_peak in that job; FP16 flops are counted with FP32.
Figures in LUNA_CPP_FIGURES (default docs/figures), style figstyle.py unchanged.
"""
import csv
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
PRESETS = {"default": ("double", "black", "o", "-"), "grad32": ("grad32", "#1f4e8c", "s", (0, (4, 2))), "grad16": ("grad16", "#2b8a4e", "^", (0, (1, 1.2))),
           "flux32": ("flux32", "#c8452d", "D", (0, (4, 2))), "mixed": ("mixed", "#7a4fa3", "v", "-")}
KERNELS = {"sweep": ("o", "gradients"), "fluxes": ("s", "fluxes"), "fluxes pass 1": ("s", "flux pass 1"), "fluxes pass 2": ("D", "flux pass 2"), "update": ("^", "update"), "update pass 1": ("^", "update")}
apply_style()


def ladder(path):
    runs, failed = {}, []
    for block in re.split(r"^== ", open(path).read(), flags=re.M)[1:]:
        head = block.split("\n")[0].split()
        if head[0] != "ours":
            continue
        side, mesh, preset = int(head[1]), head[2], head[3].split("=")[1]
        th = re.search(r"^throughput_M_per_s: (.*)$", block, re.M)
        if not th:
            error = re.search(r"failed to allocate ([\d.]+ [MG]iB) \(label=\"(\w+)\"", block)
            failed.append((side, mesh, preset, f"{error[1]} {error[2]}" if error else "failed"))
            continue
        rates = {k: float(v) for k, v in re.findall(r"(\w+)=([\d.e+-]+)", th[1])}
        mem = re.search(r"^memory: phase=steps.*?peak_MB=([\d.]+) peak_bytes_per_cell=([\d.]+).*?gpu_used_MB=([\d.]+)", block, re.M)
        runs[side, mesh, preset] = dict(hydro=rates["hydro"], step=rates["step"], faces=rates["hydro_G_face_updates_per_s"], views=float(mem[1]) / 1e3, per_cell=float(mem[2]), gpu=float(mem[3]) / 1e3)
    return runs, failed


def fig_ladder(runs, failed):
    fig = plt.figure(figsize=(2.3 * FIGSIZE[0], 1.25 * FIGSIZE[1]))
    grid = fig.add_gridspec(2, 3, height_ratios=(3, 1.5), hspace=0.08, wspace=0.08)
    sides = sorted({k[0] for k in runs})
    ticks = [s ** 3 for s in sides]
    top = [fig.add_subplot(grid[0, c]) for c in range(3)]
    low = fig.add_subplot(grid[1, :])
    for ax, (mesh, key, title) in zip(top, (("static", "hydro", "hydro, static"), ("two", "hydro", "hydro, two passes"), ("two", "step", "whole step, two passes"))):
        for preset, (name, color, marker, ls) in PRESETS.items():
            have = [s for s in sides if (s, mesh, preset) in runs]
            ax.loglog([s ** 3 for s in have], [runs[s, mesh, preset][key] / 1e3 for s in have], color=color, marker=marker, ms=6, ls=ls, label=name)
        ax.set_ylim(0.01, 0.3)
        ax.set_xticks(ticks, [""] * len(ticks))
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.text(0.04, 0.95, title, transform=ax.transAxes, va="top")
        decorate(ax)
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    for ax in top[1:]:
        ax.set_yticklabels([], minor=False)
        ax.set_yticklabels([], minor=True)
    top[0].set_ylabel("G cell updates/s")
    legend(top[2], loc="lower right", fontsize=11)
    for preset, (name, color, marker, ls) in PRESETS.items():
        have = [s for s in sides if (s, "two", preset) in runs]
        low.loglog([s ** 3 for s in have], [runs[s, "two", preset]["gpu"] for s in have], color=color, marker=marker, ms=5, ls=ls)
    low.axhline(42.4, color="#777777", lw=0.9, ls=(0, (1, 1.6)))
    for side, mesh, preset, why in failed:
        if mesh == "two":
            low.text(side ** 3, 4, f"{PRESETS[preset][0]}: does not fit", ha="right", fontsize=10.5)
    low.set_xticks(ticks, [f"${s}^3$" for s in sides])
    low.tick_params(axis="x", which="minor", bottom=False, top=False)
    low.set_ylabel("GPU GB")
    low.set_xlabel("cells")
    decorate(low)
    low.tick_params(axis="x", which="minor", bottom=False, top=False)
    save(fig, "throughput_presets")


def number(text):
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return 0.0


def group(name):
    if "::apply<" in name:
        tag = " pass 1" if "TwoPassFlux<0>" in name else " pass 2" if "TwoPassFlux<1>" in name else ""
        return ("fluxes" if "ParallelReduce" in name else "update") + tag
    for label, pattern in (("primitives", r"::primitives\(\)"), ("sweep", r"::Sweep<"), ("cell step", r"::CellStep<"), ("face step", r"::FaceStep"), ("keep", r"step_two_pass"), ("drift", r"::move\(double")):
        if re.search(pattern, name):
            return label
    return "other"


def kernels(path, steps=2.0):
    rows = [r for r in csv.reader(l for l in open(path) if l.startswith('"'))]
    if len(rows) < 3:
        return None
    col = {n: i for i, n in enumerate(rows[0])}
    total = defaultdict(lambda: defaultdict(float))
    op = "sm__sass_thread_inst_executed_op_{}_pred_on.sum"
    for r in rows[2:]:
        g = total[group(r[col["Kernel Name"]])]
        get = lambda m: number(r[col[m]])  # noqa: E731
        g["t"] += get("gpu__time_duration.sum") / steps
        g["cycles"] += get("gpc__cycles_elapsed.max") / steps
        g["bytes"] += (get("dram__bytes_read.sum") + get("dram__bytes_write.sum")) / steps
        g["f64"] += (2 * get(op.format("dfma")) + get(op.format("dadd")) + get(op.format("dmul"))) / steps
        g["f32"] += (2 * get(op.format("ffma")) + get(op.format("fadd")) + get(op.format("fmul")) + 2 * get(op.format("hfma")) + get(op.format("hadd")) + get(op.format("hmul"))) / steps
        g["fp64_pipe"] += get("sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_elapsed") * get("gpu__time_duration.sum") / steps
        g["fma_pipe"] += get("sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed") * get("gpu__time_duration.sum") / steps
        g["warps"] += get("sm__warps_active.avg.pct_of_peak_sustained_active") * get("gpu__time_duration.sum") / steps
        g["regs"] = get("launch__registers_per_thread")
    return total


def fig_roofline(data, peak, side):
    F64, F32, B = peak["F64"], peak["F32"], peak["B"]
    fig, axes = plt.subplots(1, 2, figsize=(2.15 * FIGSIZE[0], 1.2 * FIGSIZE[1]), sharey=True)
    for ax, mesh, title in zip(axes, ("static", "two"), (f"${side}^3$ static", f"${side}^3$ two passes")):
        ai = np.logspace(-2, 2, 200)
        ax.plot(ai, np.minimum(F32, ai * B * 1e3), color="black", lw=1.5, label=f"FP32 {F32 / 1e3:.1f} TFLOP/s, {B:.2f} TB/s")
        ax.plot(ai, np.minimum(F64, ai * B * 1e3), color="black", lw=0.9, ls=(0, (4, 2)), label=f"FP64 {F64 / 1e3:.2f} TFLOP/s")
        for preset, (name, color, _, _) in PRESETS.items():
            run = data.get((mesh, preset))
            if not run:
                continue
            for kernel, (marker, label) in KERNELS.items():
                if kernel not in run:
                    continue
                d = run[kernel]
                ax.loglog((d["f64"] + d["f32"]) / d["bytes"], (d["f64"] + d["f32"]) / d["t"], marker=marker, ms=8, mfc=color, mec="white", mew=0.5, ls="none", zorder=3)
            flops = sum(d["f64"] + d["f32"] for d in run.values())
            ax.loglog(flops / sum(d["bytes"] for d in run.values()), flops / sum(d["t"] for d in run.values()), marker="*", ms=15, mfc=color, mec="black", mew=0.6, ls="none", zorder=4, label=name)
        ax.set_xlim(0.02, 80)
        ax.set_ylim(30, 30000)
        ax.set_xlabel("flop per DRAM byte, FP64 + FP32")
        ax.text(0.04, 0.95, title, transform=ax.transAxes, va="top")
        decorate(ax)
    axes[0].set_ylabel("GFLOP/s, FP64 + FP32")
    legend(axes[1], loc="lower right", fontsize=10)
    for marker, label in (("o", "gradients"), ("s", "fluxes (pass 1)"), ("D", "flux pass 2"), ("^", "update"), ("*", "whole hydro step")):
        axes[0].plot([], [], marker=marker, ms=8 if marker != "*" else 13, mfc="#777777", mec="white", ls="none", label=label)
    legend(axes[0], loc="lower right", fontsize=10, handles=axes[0].get_lines()[-5:])
    save(fig, "roofline_presets")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/{name}.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(path)


def main():
    runs, failed = ladder(sys.argv[1])
    log = open(sys.argv[2]).read()
    op = lambda n: float(re.search(rf"op=roof::{n} .*?GFLOP_per_s=([\d.]+)", log)[1])  # noqa: E731
    peak = dict(F64=op("fma"), F32=op("fma32"), B=float(re.search(r"kernel=triad .*?TB_per_s=([\d.]+)", log)[1]), add32=op("add32"), mul32=op("mul32"), add64=op("add"))
    print("peaks:", peak, "failed:", failed)
    runsdir, job, side = sys.argv[3], sys.argv[4], int(sys.argv[5])
    cells = side ** 3
    print("\n| side | " + " | ".join(f"{PRESETS[p][0]} static, two hydro, two step" for p in PRESETS) + " |")
    print("|---|" + "---|" * len(PRESETS))
    for s in sorted({k[0] for k in runs}):
        row = []
        for p in PRESETS:
            a, b = runs.get((s, "static", p)), runs.get((s, "two", p))
            row.append(f"{a['hydro'] / 1e3:.3f}, " + (f"{b['hydro'] / 1e3:.3f}, {b['step'] / 1e3:.3f}" if b else "no, no"))
        print(f"| {s} | " + " | ".join(row) + " |")
    print("\n| preset | peak B/cell static | two | GPU GB 256^3 static | two |")
    print("|---|---|---|---|---|")
    for p in PRESETS:
        a, b, c, d = (runs.get(k) for k in ((128, "static", p), (128, "two", p), (256, "static", p), (256, "two", p)))
        print(f"| {PRESETS[p][0]} | {a['per_cell']:.0f} | {b['per_cell']:.0f} | {c['gpu']:.1f} | {d['gpu'] if d else 0:.1f} |")
    data = {}
    print("\n| preset | mesh | kernel | G/s | FP64 flop/cell | FP32 flop/cell | B/cell | flop/B | GFLOP/s | TB/s | regs | warps % | x to mix roof |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for p in PRESETS:
        for mesh in ("static", "two"):
            run = kernels(f"{runsdir}/pre_{side}_{mesh}_{p}-{job}.csv")
            if not run:
                print(f"| {PRESETS[p][0]} | {mesh} | no data |")
                continue
            data[mesh, p] = run
            for name, d in sorted(run.items(), key=lambda kv: -kv[1]["t"]):
                if name not in KERNELS and name not in ("update pass 2",):
                    continue
                t = d["t"] * 1e-9
                t_f = d["f64"] / (peak["F64"] * 1e9) + d["f32"] / (peak["F32"] * 1e9)
                t_b = d["bytes"] / (peak["B"] * 1e12)
                flops = d["f64"] + d["f32"]
                print(f"| {PRESETS[p][0]} | {mesh} | {name} | {cells / t / 1e9:.3f} | {d['f64'] / cells:.0f} | {d['f32'] / cells:.0f} | {d['bytes'] / cells:.0f} | {flops / d['bytes']:.2f} | "
                      f"{flops / t / 1e9:.0f} | {d['bytes'] / t / 1e12:.2f} | {d['regs']:.0f} | {d['warps'] / d['t']:.0f} | {t / max(t_f, t_b):.1f} |")
            f64 = sum(d["f64"] for d in run.values()) / cells
            f32 = sum(d["f32"] for d in run.values()) / cells
            byt = sum(d["bytes"] for d in run.values()) / cells
            tt = sum(d["t"] for d in run.values()) * 1e-9
            print(f"| {PRESETS[p][0]} | {mesh} | all hydro | {cells / tt / 1e9:.3f} | {f64:.0f} | {f32:.0f} | {byt:.0f} | {(f64 + f32) / byt:.2f} | {(f64 + f32) * cells / tt / 1e9:.0f} | {byt * cells / tt / 1e12:.2f} | | | |")
    fig_ladder({k: v for k, v in runs.items() if k[0] >= 32}, [f for f in failed if f[0] >= 32])
    fig_roofline(data, peak, side)


main()
