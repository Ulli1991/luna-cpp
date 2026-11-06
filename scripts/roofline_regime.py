"""DRAM and L2 bytes per cell by size, from `regime` of scripts/roofline_a100.sh (caches left alone between kernels).

    python3 scripts/roofline_regime.py <job> <runs> <side ...>

Medians over the steps of an 8-step static run, the first step left out.
"""
import csv
import re
import statistics
import sys

job, runs = sys.argv[1:3]
NAMES = (("sweep", "::Sweep<"), ("fluxes", "ParallelReduce"), ("update", "ParallelFor"))
print("| side | MB of views | sweep DRAM B/cell | fluxes | update | step | L2 B/cell (step) | DRAM / L2 |")
print("|---|---|---|---|---|---|---|---|")
for side in sys.argv[3:]:
    rows = [r for r in csv.reader(l for l in open(f"{runs}/regime_{side}-{job}.csv") if l.startswith('"'))]
    col = {name: i for i, name in enumerate(rows[0])}
    value = lambda r, m: float(r[col[m]].replace(",", "") or 0)  # noqa: E731
    cells = int(side) ** 3
    per = {}
    dram_step, l2_step = [], []
    for r in rows[2:]:
        name = r[col["Kernel Name"]]
        if "FiniteVolume" not in name:
            continue
        bytes_ = value(r, "dram__bytes_read.sum") + value(r, "dram__bytes_write.sum")
        for label, pat in NAMES:
            if pat in name and (label == "sweep" or "::apply<" in name):
                per.setdefault(label, []).append(bytes_)
                break
        dram_step.append(bytes_)
        l2_step.append(value(r, "lts__t_bytes.sum"))
    med = {k: statistics.median(v[1:]) / cells for k, v in per.items()}
    # 6 launches per step; drop the setup launches, keep whole steps
    d = sum(dram_step[-42:]) / 7 / cells
    l = sum(l2_step[-42:]) / 7 / cells
    print(f"| {side} | {cells * 2252 / 1e6:.0f} | {med.get('sweep', 0):.0f} | {med.get('fluxes', 0):.0f} | {med.get('update', 0):.0f} | {d:.0f} | {l:.0f} | {d / l:.2f} |")
