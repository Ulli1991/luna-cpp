"""Two states (float64 .npy of the same shape) value by value: raw-bit and per-variable relative differences, exiting non-zero on failure.

    python grid_compare.py [--rtol=<tol>] [--atol=<tol>] <a.npy> <b.npy> [label]

With --rtol=0 (default, for bit-exact builds), requires exact IEEE-754 uint64 raw-bit identity (distinguishing -0.0 and +0.0)
and rejects any NaN/Inf. With --rtol=<tol> > 0 (for FMA builds), requires finite arrays and checks EVERY conserved variable
individually: max(|a[v] - b[v]|) <= rtol * scale_v + atol, where scale_v = max(|b[v]|) when positive, else a physical
momentum/velocity reference scale sqrt(max(|b[0]|) * max(|b[-1]|)) (or 1.0 for 1-variable / zero arrays) so a 100% error in a
unit-scale density or momentum field is never masked by a 1e12 energy field, while near-zero vanishing momentum components are
bounded against the physical momentum scale.
"""
import math
import sys

import numpy as np

rtol = 0.0
atol = 0.0
args = []
for arg in sys.argv[1:]:
    if arg.startswith("--rtol="):
        rtol = float(arg.split("=", 1)[1])
    elif arg.startswith("--atol="):
        atol = float(arg.split("=", 1)[1])
    else:
        args.append(arg)

if len(args) < 2:
    sys.exit("Usage: grid_compare.py [--rtol=<tol>] [--atol=<tol>] <a.npy> <b.npy> [label]")

a, b = np.load(args[0]), np.load(args[1])
label = args[2] if len(args) > 2 else ""
if a.shape != b.shape or a.dtype != np.float64 or b.dtype != np.float64 or a.ndim < 1 or a.size == 0:
    print(f"compare {label}: FAIL shape/dtype mismatch ({a.shape} {a.dtype} vs {b.shape} {b.dtype})")
    sys.exit(1)

bad_nonfinite = int((~np.isfinite(a)).sum() + (~np.isfinite(b)).sum())
raw_same = np.ascontiguousarray(a).view(np.uint64) == np.ascontiguousarray(b).view(np.uint64)
n_raw_diff = int((~raw_same).sum())

if bad_nonfinite == 0:
    global_scale = max(float(np.max(np.abs(b))), 1.0)
    max_rel = float(np.max(np.abs(a - b)) / global_scale)
    # Physical momentum scale sqrt(rho_max * E_max) for vanishing transverse momentum components in 5-field Euler states:
    mom_floor = 0.0
    if b.shape[0] >= 3:
        rho_max = float(np.max(np.abs(b[0])))
        eng_max = float(np.max(np.abs(b[-1])))
        mom_floor = math.sqrt(rho_max * eng_max) if (rho_max > 0.0 and eng_max > 0.0) else 1.0
    per_var = []
    var_ok = True
    for v in range(a.shape[0]):
        diff_v = float(np.max(np.abs(a[v] - b[v])))
        peak_v = float(np.max(np.abs(b[v])))
        is_momentum = (b.shape[0] >= 3) and (0 < v < b.shape[0] - 1)
        denom_v = max(peak_v, mom_floor) if is_momentum else (peak_v if peak_v > 0.0 else 1.0)
        eff_denom = denom_v + (atol / rtol if rtol > 0.0 else 0.0)
        rel_v = diff_v / denom_v if denom_v > 0.0 else diff_v
        per_var.append(rel_v)
        if rtol > 0.0 and diff_v > rtol * denom_v + atol:
            var_ok = False
    worst_var = max(per_var) if per_var else 0.0
else:
    max_rel = float("nan")
    worst_var = float("nan")
    per_var = [float("nan")] * a.shape[0]
    var_ok = False

ok = (bad_nonfinite == 0) and ((n_raw_diff == 0) if rtol == 0.0 else var_ok)
status = "PASS" if ok else "FAIL"
print(
    f"compare {label} [{status} rtol={rtol:g}]: {n_raw_diff} of {a.size} raw-bit values differ "
    f"(nonfinite={bad_nonfinite}), worst_var={worst_var:.3e}, global={max_rel:.3e}; per variable {[f'{x:.3e}' for x in per_var]}"
)
sys.exit(0 if ok else 1)
