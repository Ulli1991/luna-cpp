"""Kernel time per step from `nsys stats -r cuda_gpu_kern_sum -f csv`: sums all captured post-warmup GPU kernels and
divides by the exact number of complete steps executed inside the capture window (rejecting missing or mismatched counts).

    python nsys_kernel_sum.py <kern_sum.csv> <captured_steps> <cells> [label] [--log=<run.log>]
"""
import csv
import re
import sys

log_path = None
pos = []
for a in sys.argv[1:]:
    if a.startswith("--log="):
        log_path = a.split("=", 1)[1]
    else:
        pos.append(a)

if len(pos) < 3:
    sys.exit("Usage: nsys_kernel_sum.py <kern_sum.csv> <captured_steps> <cells> [label] [--log=<run.log>]")

path, expected_steps, cells = pos[0], int(pos[1]), float(pos[2])
label = pos[3] if len(pos) > 3 else ""
if expected_steps <= 0:
    sys.exit(f"nsys_kernel_sum.py ({label}): captured_steps={expected_steps} must be positive")

if log_path is not None:
    text = open(log_path).read()
    m = re.search(r"\bprofiled_steps=(\d+)\b", text)
    if not m:
        sys.exit(f"nsys_kernel_sum.py ({label}): missing profiled_steps=<N> in {log_path}")
    actual_steps = int(m.group(1))
    if actual_steps != expected_steps:
        sys.exit(f"nsys_kernel_sum.py ({label}): profiled_steps={actual_steps} != expected {expected_steps} in {log_path}")

rows = [r for r in csv.DictReader(line for line in open(path) if line.strip() and not line.startswith("NOTICE"))]
if not rows:
    sys.exit(f"nsys_kernel_sum.py ({label}): no CUDA kernel rows found in {path}")

total_ns = sum(float(r["Total Time (ns)"]) for r in rows)
ms = total_ns / expected_steps / 1e6
top = sorted(rows, key=lambda r: -float(r["Total Time (ns)"]))[:6]
print(
    f"kernels {label}: {ms:.4f} ms/step = {ms * 1e6 / cells:.4f} ns/cell = {cells / (ms * 1e-3) / 1e9:.4f} G "
    f"(post-warmup kernel time only, {expected_steps} steps); "
    + "; ".join(
        f"{r['Name'][:40]} {float(r['Total Time (ns)']) / expected_steps / 1e6:.3f} ms "
        f"x{float(r['Instances']) / expected_steps:.2f}"
        for r in top
    )
)
