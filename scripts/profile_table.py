"""Per-kernel tables from the `hw` CSVs of scripts/profile_a100.sh.

    python3 scripts/profile_table.py <hw.csv> <side> <steps in window> [out.json]

Time goes to five classes, shares of the warps' issue slots (ncu's warp states), summed over active warps:
memory wait = long scoreboard + L1 and memory-pipe throttle; arithmetic = instruction selected + math pipe throttle + short scoreboard + wait
(a fixed-latency result not yet back); branch = branch resolving + no instruction; other = not selected and the rest.
Lanes idle is a share of the issued work: 1 - threads per instruction / 32 (divergence and predication).
"""
import csv
import json
import re
import sys
from collections import defaultdict

STALL = "smsp__warp_issue_stalled_{}_per_warp_active.pct"
STALLS = "long_scoreboard short_scoreboard math_pipe_throttle lg_throttle mio_throttle tex_throttle branch_resolving no_instruction imc_miss barrier wait sleeping not_selected selected dispatch_stall drain misc membar".split()
OPS = "bit control conversion dadd dfma dmul fp32 fp64 integer memory misc uniform".split()
SUM = ["gpu__time_duration.sum", "gpc__cycles_elapsed.max", "dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_bytes.sum",
       "smsp__inst_executed.sum", "sm__sass_thread_inst_executed.sum", "sm__sass_inst_executed.sum", "sm__sass_branch_targets.sum",
       "sm__sass_branch_targets_threads_divergent.sum", "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
       "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum", "l1tex__t_bytes_pipe_lsu_mem_global_op_ld_lookup_hit.sum",
       "l1tex__t_bytes_pipe_lsu_mem_global_op_ld_lookup_miss.sum", "sm__sass_sectors_mem_global.sum"] + [f"sm__sass_thread_inst_executed_op_{o}_pred_on.sum" for o in OPS]
RATE = ["sm__warps_active.avg.pct_of_peak_sustained_active", "sm__throughput.avg.pct_of_peak_sustained_elapsed", "sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_elapsed",
        "smsp__thread_inst_executed_per_inst_executed.ratio", "smsp__issue_active.avg.pct_of_peak_sustained_active", "l1tex__t_sector_hit_rate.pct", "lts__t_sector_hit_rate.pct",
        "lts__t_sector_op_read_hit_rate.pct", "lts__t_sector_op_write_hit_rate.pct", "launch__registers_per_thread", "launch__occupancy_limit_registers", "launch__occupancy_limit_warps",
        "launch__occupancy_limit_blocks", "launch__occupancy_limit_shared_mem", "launch__occupancy_per_register_count", "launch__occupancy_per_block_size", "launch__block_size",
        "launch__grid_size", "launch__thread_count"] + [STALL.format(s) for s in STALLS]


def number(text):
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return float("nan")


def group(name):
    if "::apply<" in name:
        tag = " pass 1" if "TwoPassFlux<0>" in name else " pass 2" if "TwoPassFlux<1>" in name else ""
        return ("fluxes" if "ParallelReduce" in name else "update") + tag
    for label, pattern in (("primitives", r"::primitives\(\)"), ("sweep", r"::Sweep<"), ("cell step", r"::CellStep<"), ("face step", r"::FaceStep"),
                           ("keep centroids", r"step_two_pass"), ("drift", r"::move\(double")):
        if re.search(pattern, name):
            return label
    m = re.search(r"\(instance (\d+)\)", name)
    tag = f" #{m[1]}" if m else ""
    for label, pattern in (("repair", r"tet_repair::repair"), ("screen", r"move_screened"), ("faces", r"tet_mesh::faces"), ("face numbers", r"number_faces"), ("rings", r"update_face_rings"),
                           ("cell sums", r"CellSumsWarp"), ("cell sort", r"CellSortWarp"), ("cells", r"cells_incremental"), ("centres", r"circumcentres"), ("snap positions", r"snap_positions"), ("snap", r"exact_predicates::snap")):
        if re.search(pattern, name):
            return label + (tag if label in ("repair", "cells", "face numbers", "rings") else "")
    return "other"


def main():
    path, side, steps = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    rows = [r for r in csv.reader(l for l in open(path) if l.startswith('"'))]
    col = {name: i for i, name in enumerate(rows[0])}
    missing = [m for m in SUM + RATE if m not in col]
    if missing:
        print("missing metrics:", missing)
    total = defaultdict(lambda: defaultdict(float))
    for r in rows[2:]:
        g = total[group(r[col["Kernel Name"]])]
        t = number(r[col["gpu__time_duration.sum"]])
        g["launches"] += 1
        complete = not any(number(r[col[m]]) != number(r[col[m]]) for m in SUM + RATE if m in col)
        if not complete:  # a launch that a relaunch did not repeat (mesh repair rounds change the launches): scaled from the complete ones
            continue
        g["complete"] += 1
        for m in SUM:
            if m in col:
                g[m] += number(r[col[m]])
        for m in RATE:
            if m in col:
                g[m] += number(r[col[m]]) * t
    cells = side ** 3
    out = {}
    for name, g in sorted(total.items(), key=lambda kv: -kv[1]["gpu__time_duration.sum"]):
        t = g["gpu__time_duration.sum"]
        if g["complete"] == 0:
            print(f"{name}: no launch complete in all passes ({g['launches']:.0f})")
            continue
        scale = g["launches"] / g["complete"]
        d = {m: g[m] / t for m in RATE if m in col}
        d.update({m: g[m] * scale / steps for m in SUM if m in col})
        d["launches"] = g["launches"] / steps
        s = lambda k: d.get(STALL.format(k), 0.0)  # noqa: E731
        d["memory"] = s("long_scoreboard") + s("lg_throttle") + s("mio_throttle") + s("tex_throttle")
        d["arith"] = s("selected") + s("math_pipe_throttle") + s("short_scoreboard") + s("wait")
        d["branch"] = s("branch_resolving") + s("no_instruction")
        d["sched"] = 100 - d["memory"] - d["arith"] - d["branch"]
        d["lanes_idle"] = 100 * (1 - d["smsp__thread_inst_executed_per_inst_executed.ratio"] / 32)
        out[name] = d
    print(f"\n{path}: clock {max(d['gpc__cycles_elapsed.max'] / d['gpu__time_duration.sum'] for d in out.values()) * 1e3:.0f} MHz")
    print("| kernel | G/s | memory wait % | arith % | branch % | sched % | lanes idle % | warps % | regs | occ. limit regs | blocks | L1 hit % | L2 hit % | L2 read hit % | sectors/load |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, d in out.items():
        print(f"| {name} | {cells / d['gpu__time_duration.sum']:.3f} | {d['memory']:.0f} | {d['arith']:.0f} | {d['branch']:.1f} | {d['sched']:.0f} | {d['lanes_idle']:.0f} | "
              f"{d['sm__warps_active.avg.pct_of_peak_sustained_active']:.0f} | {d['launch__registers_per_thread']:.0f} | {d['launch__occupancy_limit_registers']:.0f} | {d['launch__occupancy_limit_blocks']:.0f} | "
              f"{d['l1tex__t_sector_hit_rate.pct']:.0f} | {d['lts__t_sector_hit_rate.pct']:.0f} | {d['lts__t_sector_op_read_hit_rate.pct']:.0f} | "
              f"{d['l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum'] / max(d['l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum'], 1):.1f} |")
    print("\n| kernel | inst/cell | fp64 | integer | memory | control | conversion | other | thread/inst | divergent branch targets % | L1 sectors/cell | SASS sectors/cell |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, d in out.items():
        op = lambda k: d[f"sm__sass_thread_inst_executed_op_{k}_pred_on.sum"] / cells  # noqa: E731
        inst = d["sm__sass_thread_inst_executed.sum"] / cells
        known = op("fp64") + op("integer") + op("memory") + op("control") + op("conversion")
        print(f"| {name} | {inst:.0f} | {op('fp64'):.0f} | {op('integer'):.0f} | {op('memory'):.0f} | {op('control'):.0f} | {op('conversion'):.0f} | {inst - known:.0f} | "
              f"{d['smsp__thread_inst_executed_per_inst_executed.ratio']:.1f} | {100 * d['sm__sass_branch_targets_threads_divergent.sum'] / max(d['sm__sass_branch_targets.sum'], 1):.1f} | "
              f"{d['l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum'] / cells:.0f} | {d['sm__sass_sectors_mem_global.sum'] / cells:.0f} |")
    if len(sys.argv) > 4:
        json.dump(out, open(sys.argv[4], "w"), indent=1)


main()
