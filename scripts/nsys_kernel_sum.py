"""Kernel time per step from `nsys stats -r cuda_gpu_kern_sum -f csv`: the sum over all kernels, divided by the total steps
executed inside the profiled process (steps + warm, unless `--warm=N` is passed or nsys capture-range=cudaProfilerApi is used).

    python nsys_kernel_sum.py <kern_sum.csv> <steps> <cells> [label] [--warm=0]
"""
import csv
import sys

warm = 0
pos = []
for a in sys.argv[1:]:
    if a.startswith("--warm="):
        warm = int(a.split("=", 1)[1])
    else:
        pos.append(a)
path, steps, cells = pos[0], int(pos[1]), float(pos[2])
label = pos[3] if len(pos) > 3 else ""
executed = steps + warm
if executed <= 0:
    sys.exit("nsys_kernel_sum.py: steps + warm must be positive")
rows = [r for r in csv.DictReader(line for line in open(path) if line.strip() and not line.startswith("NOTICE"))]
total_ns = sum(float(r["Total Time (ns)"]) for r in rows)
ms = total_ns / executed / 1e6
top = sorted(rows, key=lambda r: -float(r["Total Time (ns)"]))[:6]
note = f"{steps}+{warm} warm={executed} steps" if warm else f"{executed} steps"
print(f"kernels {label}: {ms:.4f} ms/step = {ms * 1e6 / cells:.4f} ns/cell = {cells / (ms * 1e-3) / 1e9:.4f} G (kernel time only, {note}); "
      + "; ".join(f"{r['Name'][:40]} {float(r['Total Time (ns)']) / executed / 1e6:.3f} ms x{float(r['Instances']) / executed:.1f}" for r in top))
