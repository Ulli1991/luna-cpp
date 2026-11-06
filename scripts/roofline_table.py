"""Per-kernel roofline numbers from the ncu CSVs and job logs of scripts/roofline_a100.sh.

    python3 scripts/roofline_table.py <runs> <logs> <out.json> <side:mesh:job:steps[:tag]> ...

Specs with the same side and mesh are one table: tag is the filtered part of the step (_hydro, _mesh, _repair).

Flops are SASS counts: 2 DFMA + DADD + DMUL. Each launch of the window is summed by kernel group and divided by the steps of
the window. F_fma is the fma of roof_peak in the job (the clock of that GPU), B the best triad of all jobs given (it does not
follow the core clock; a job's own run is 2 % below at most). The arithmetic limit of a kernel is what its FP64 pipe needs:
t_F = t * pipe %, cycles the pipe was busy, which holds the instruction mix and SIMT divergence (whole warps for few threads);
F_mix = flops / t_F, at most F_fma. Kernels below 20 us per step are left out of the tables, not out of the totals.
"""
import csv
import json
import re
import sys
from collections import defaultdict

SASS = "sm__sass_thread_inst_executed_op_{}_pred_on.sum"
GROUPS = [("primitives", r"::primitives\(\)"), ("gradients sweep", r"::Sweep<"), ("cell step", r"::CellStep<"), ("face step", r"::FaceStep"),
          ("keep centroids", r"step_two_pass"), ("drift", r"::move\(double"), ("positions", r"::positions|::refresh")]
PASS = {"FaceFlux<1, 0>": "", "FaceFlux<1, 1>": "", "TwoPassFlux<0>": " pass 1", "TwoPassFlux<1>": " pass 2"}
MESH = [r"move_screened", r"tet_repair::repair", r"circumcentres", r"number_faces", r"update_face_rings", r"tet_mesh::faces",
        r"cells_incremental", r"CellSortWarp", r"CellSumsWarp", r"snap_positions", r"exact_predicates::snap"]


def number(text):
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return float("nan")


def group(name):
    if "::apply<" in name:
        tag = next(v for k, v in PASS.items() if k in name)
        return ("fluxes" if "ParallelReduce" in name else "update") + tag
    for label, pattern in GROUPS:
        if re.search(pattern, name):
            return label
    for pattern in MESH:
        if re.search(pattern, name):
            return "mesh " + pattern.split("::")[-1]
    return "other " + name[:60]


def roofs(log):
    text = open(log).read()
    fp = {m[0]: float(m[1]) for m in re.findall(r"op=roof::(\w+) .*?GFLOP_per_s=([\d.]+)", text)}
    stream = {m[0]: float(m[1]) for m in re.findall(r"kernel=(\w+) .*?TB_per_s=([\d.]+)", text)}
    faces = re.search(r"^mesh: n=(\d+) .*?faces=(\d+)", text, re.M)
    return dict(F_fma=fp["fma"], F_add=fp["add"], B=stream["triad"], cells=int(faces[1]), faces=int(faces[2]))


def kernels(path, steps):
    rows = [r for r in csv.reader(l for l in open(path) if l.startswith('"'))]
    col = {name: i for i, name in enumerate(rows[0])}
    total = defaultdict(lambda: defaultdict(float))

    def get(r, metric):
        return number(r[col[metric]])

    for r in rows[2:]:
        g = total[group(r[col["Kernel Name"]])]
        t = get(r, "gpu__time_duration.sum")  # ns
        g["launches"] += 1
        g["t_ns"] += t
        g["cycles"] += get(r, "gpc__cycles_elapsed.max")
        g["dram"] += get(r, "dram__bytes_read.sum") + get(r, "dram__bytes_write.sum")
        g["l2"] += get(r, "lts__t_bytes.sum")
        g["fma"] += get(r, SASS.format("dfma"))
        g["add"] += get(r, SASS.format("dadd"))
        g["mul"] += get(r, SASS.format("dmul"))
        g["fp64"] += get(r, SASS.format("fp64"))
        for key, metric in (("dram_pct", "dram__throughput.avg.pct_of_peak_sustained_elapsed"),
                            ("fp_pct", "sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_elapsed"),
                            ("sm_pct", "sm__throughput.avg.pct_of_peak_sustained_elapsed"),
                            ("warps", "sm__warps_active.avg.pct_of_peak_sustained_active"),
                            ("stall", "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"),
                            ("regs", "launch__registers_per_thread")):
            g[key] += get(r, metric) * t  # time-weighted
    for g in total.values():
        t = g["t_ns"]
        for key in ("dram_pct", "fp_pct", "sm_pct", "warps", "stall", "regs"):
            g[key] /= t
        for key in ("t_ns", "cycles", "dram", "l2", "fma", "add", "mul", "fp64", "launches"):
            g[key] /= steps
    return total


def derive(g, roof):
    flops = 2 * g["fma"] + g["add"] + g["mul"]
    t = g["t_ns"] * 1e-9
    clock_scale = 1.0
    d = dict(g)
    d["clock_MHz"] = g["cycles"] / t / 1e6
    d["flops"] = flops
    d["ai"] = flops / max(g["dram"], 1)
    d["GFLOP"] = flops / t / 1e9
    d["TBs"] = g["dram"] / t / 1e12
    F = roof["F_fma"] * clock_scale
    d["F_mix"] = min(F, d["GFLOP"] / (g["fp_pct"] / 100)) if g["fp_pct"] > 0.5 else F
    d["t_roof"] = max(flops / (d["F_mix"] * 1e9), g["dram"] / (roof["B"] * 1e12))
    d["roof_GFLOP"] = min(d["F_mix"], d["ai"] * roof["B"] * 1e3)
    d["distance"] = t / d["t_roof"] if d["t_roof"] > 0 else float("inf")
    d["limit"] = "F" if flops / (d["F_mix"] * 1e9) >= g["dram"] / (roof["B"] * 1e12) else "B"
    d["M_cells"] = roof["cells"] / t / 1e6
    d["M_cells_roof"] = roof["cells"] / d["t_roof"] / 1e6
    d["B_pct"] = 100 * d["TBs"] / roof["B"]
    return d


def main():
    runs, logs, out = sys.argv[1:4]
    parts = defaultdict(list)
    for spec in sys.argv[4:]:
        side, mesh, job, steps, *tag = spec.split(":") + [""]
        parts[side, mesh].append((job, float(steps), tag[0]))
    B = max(roofs(f"{logs}/roof-{job}.out")["B"] for specs in parts.values() for job, _, _ in specs)
    result = {}
    for (side, mesh), specs in parts.items():
        rows, roof = {}, None
        for job, steps, tag in specs:
            # Each part against the roof of its own job: the GPUs differ.
            roof = dict(roofs(f"{logs}/roof-{job}.out"), B=B)
            for name, g in kernels(f"{runs}/ncu_{side}_{mesh}{tag}-{job}.csv", steps).items():
                rows[name] = dict(derive(g, roof), job=job, F_fma=roof["F_fma"], B=roof["B"])
        job = "+".join(s[0] for s in specs)
        result[f"{side}_{mesh}"] = dict(roof=roof, job=job, kernels=rows)
        print(f"\n{side}^3 {mesh}, job {job}: n={roof['cells']} faces={roof['faces']} F={roof['F_fma']:.0f} GFLOP/s B={roof['B']:.3f} TB/s")
        print("| kernel | launches | ms/step | flop/cell | flop/face | B/cell | AI | GFLOP/s | TB/s | FP64 pipe % | DRAM % sust. | warps % | stall % | regs | x roof | limit | M/s | M/s roof |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for name, d in sorted(rows.items(), key=lambda kv: -kv[1]["t_ns"]):
            if d["t_ns"] < 2e4:
                continue
            print(f"| {name} | {d['launches']:.0f} | {d['t_ns'] / 1e6:.2f} | {d['flops'] / roof['cells']:.0f} | {d['flops'] / roof['faces']:.0f} | {d['dram'] / roof['cells']:.0f} | "
                  f"{d['ai']:.2f} | {d['GFLOP']:.0f} | {d['TBs']:.3f} | {d['fp_pct']:.0f} | {d['B_pct']:.0f} | {d['warps']:.0f} | {d['stall']:.0f} | {d['regs']:.0f} | "
                  f"{d['distance']:.1f} | {d['limit']} | {d['M_cells']:.0f} | {d['M_cells_roof']:.0f} |")
        t = sum(d["t_ns"] for d in rows.values()) * 1e-9
        t_roof = sum(d["t_roof"] for d in rows.values())
        print(f"sum of kernels {t * 1e3:.2f} ms/step = {roof['cells'] / t / 1e6:.1f} M/s; at the roof {t_roof * 1e3:.2f} ms/step = {roof['cells'] / t_roof / 1e6:.0f} M/s")
    json.dump(result, open(out, "w"), indent=1)


main()
