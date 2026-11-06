"""Source lines of each kernel from `ncu --import report --page source --print-source cuda,sass --csv` (scripts/profile_a100.sh).

    python3 scripts/profile_source.py <file.cuda.csv> [lines per kernel] [source root prefix, default /src/]

Rows of the report are SASS instructions, each with the innermost inlined source line. Instructions inside Kokkos headers (view accessors, math)
are given to the nearest project line before them in address order, so a load through a view counts at the line that asked for it. Long-scoreboard
samples land on the instruction waiting for the data, not on the load. Printed per kernel: PC samples by reason, then the top lines with samples, share of
all samples, long-scoreboard share, memory sectors per thread-instruction count and divergent branches.
"""
import csv
import re
import sys
from collections import defaultdict

REASONS = {"stall_long_sb": "memory", "stall_lg": "memory", "stall_mio": "memory", "stall_tex": "memory", "stall_short_sb": "dependency", "stall_math": "pipe", "stall_selected": "issued",
           "stall_not_selected": "not selected", "stall_branch_resolving": "branch", "stall_no_inst": "icache", "stall_imc": "icache", "stall_wait": "wait"}


def short(name):
    for label, pattern in (("gradients sweep", r"::Sweep<"), ("cell step", r"::CellStep<"), ("face step", r"::FaceStep"), ("primitives", r"::primitives\("), ("drift", r"::move\("),
                           ("keep", r"step_two_pass"), ("repair", r"tet_repair::repair"), ("screen", r"move_screened"), ("faces", r"tet_mesh::faces"), ("numbers", r"number_faces"),
                           ("rings", r"update_face_rings"), ("cell sums", r"CellSumsWarp"), ("cell sort", r"CellSortWarp"), ("cells", r"cells_incremental"),
                           ("centres", r"circumcentres"), ("snap", r"snap")):
        if re.search(pattern, name):
            lam = re.search(r"\(instance (\d+)\)", name)
            return label + (f" #{lam[1]}" if lam and label in ("repair", "cells", "numbers", "rings") else "")
    if "::apply<" in name:
        tag = " pass 1" if re.search(r"TwoPassFlux<\(bool\)0>", name) else " pass 2" if re.search(r"TwoPassFlux<\(bool\)1>", name) else ""
        return ("fluxes" if "ParallelReduce" in name else "update") + tag
    return name[:50]


def value(text):
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return 0.0


def main():
    path = sys.argv[1]
    top = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    root = sys.argv[3] if len(sys.argv) > 3 else "/src/"
    kernels = defaultdict(list)
    file_path, func, col = "", "", {}
    line, text = 0, ""
    for r in csv.reader(open(path)):
        if not r:
            continue
        if r[0] == "File Path":
            file_path = r[1]
        elif r[0] == "Function Name":
            func = r[1]
        elif r[0] == "Line No":
            col = {name: i for i, name in enumerate(r)}
        elif len(r) > 20 and r[0]:
            line, text = int(r[0]), r[1]
        elif len(r) > 20 and r[2].startswith("0x"):
            kernels[short(func)].append((int(r[2], 16), file_path, line, text, r, col))
    for name, rows in kernels.items():
        rows.sort(key=lambda x: x[0])
        site = None
        lines = defaultdict(lambda: defaultdict(float))
        total = defaultdict(float)
        for addr, f, ln, src, r, col in rows:
            if root in f and "/include/" not in f:
                site = (f.split("/")[-1], ln, src.strip()[:88])
            key = site or (f.split("/")[-1], ln, src.strip()[:88])
            g = lines[key]
            samples = value(r[col["# Samples"]])
            total["samples"] += samples
            g["samples"] += samples
            for c, label in REASONS.items():
                v = value(r[col[c]])
                total[label] += v
                g[label] += v
            g["sectors"] += value(r[col["L2 Theoretical Sectors Global"]])
            total["sectors"] += value(r[col["L2 Theoretical Sectors Global"]])
            g["threads"] += value(r[col["Thread Instructions Executed"]])
            g["divergent"] += value(r[col["Divergent Branches"]])
            if r[col["Address Space"]] == "Global":
                g["loads"] += value(r[col["Thread Instructions Executed"]])
        n = max(total["samples"], 1)
        print(f"\n### {name}: {n:.0f} samples, L2 sectors {total['sectors']:.3g}; " + ", ".join(f"{k} {100 * total[k] / n:.0f} %" for k in dict.fromkeys(REASONS.values())))
        print("| line | samples % | memory wait % of line | sectors % | code |")
        print("|---|---|---|---|---|")
        for key, g in sorted(lines.items(), key=lambda kv: -kv[1]["samples"])[:top]:
            code = key[2].replace("|", "\\|")
            print(f"| {key[0]}:{key[1]} | {100 * g['samples'] / n:.1f} | {100 * g['memory'] / max(g['samples'], 1):.0f} | {100 * g['sectors'] / max(total['sectors'], 1):.1f} | `{code}` |")


main()
