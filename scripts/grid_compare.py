"""Two states (float64 .npy of the same shape) value by value: raw-bit and relative differences, exiting non-zero on failure.

    python grid_compare.py [--rtol=<tol>] <a.npy> <b.npy> [label]

With --rtol=0 (default, for bit-exact builds), requires exact IEEE-754 uint64 raw-bit identity (distinguishing -0.0 and +0.0)
and rejects any NaN/Inf. With --rtol=<tol> > 0 (for FMA builds), requires finite arrays and max(|a - b|) / max(|b|) <= tol.
"""
import sys

import numpy as np

rtol = 0.0
args = []
for arg in sys.argv[1:]:
    if arg.startswith("--rtol="):
        rtol = float(arg.split("=", 1)[1])
    else:
        args.append(arg)

a, b = np.load(args[0]), np.load(args[1])
label = args[2] if len(args) > 2 else ""
if a.shape != b.shape or a.dtype != np.float64 or b.dtype != np.float64:
    print(f"compare {label}: FAIL shape/dtype mismatch ({a.shape} {a.dtype} vs {b.shape} {b.dtype})")
    sys.exit(1)

bad_nonfinite = int((~np.isfinite(a)).sum() + (~np.isfinite(b)).sum())
raw_same = np.ascontiguousarray(a).view(np.uint64) == np.ascontiguousarray(b).view(np.uint64)
n_raw_diff = int((~raw_same).sum())
scale = float(np.max(np.abs(b))) if b.size and np.all(np.isfinite(b)) else 0.0
denom = scale if scale > 0.0 else 1.0
max_rel = float(np.max(np.abs(a - b)) / denom) if a.size and bad_nonfinite == 0 else float("nan")
per_var = [
    float(np.max(np.abs(a[v] - b[v])) / max(float(np.max(np.abs(b[v]))), 1e-300)) if bad_nonfinite == 0 else float("nan")
    for v in range(a.shape[0])
]
ok = (bad_nonfinite == 0) and ((n_raw_diff == 0) if rtol == 0.0 else (max_rel <= rtol))
status = "PASS" if ok else "FAIL"
print(
    f"compare {label} [{status} rtol={rtol:g}]: {n_raw_diff} of {a.size} raw-bit values differ "
    f"(nonfinite={bad_nonfinite}), largest {max_rel:.3e} of max|U|; per variable {per_var}"
)
sys.exit(0 if ok else 1)
