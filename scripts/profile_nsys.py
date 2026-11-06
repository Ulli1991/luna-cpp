"""The time of a step from an nsys trace (sqlite export; scripts/profile_a100.sh mode nsys): launches, busy time, gaps, CUDA API calls, copies.

    python3 scripts/profile_nsys.py <trace.sqlite> [first step]

Steps run from one launch of the marker kernel to the next (hydro: primitives; voronoi_bench: exact_predicates::snap). Small kernel: under 20 us. Gap: time between
kernels and copies with neither running; the host (fence, reduction read-back, Kokkos, our code) or the launch path spends it.
"""
import sqlite3
import sys
from collections import defaultdict

db = sqlite3.connect(sys.argv[1])
first = int(sys.argv[2]) if len(sys.argv) > 2 else 5
names = dict(db.execute("select id, value from StringIds"))
tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
kernels = [(s, e, names.get(n, ""), c) for s, e, n, c in db.execute("select start, end, demangledName, correlationId from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
copies = []
for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
    if table in tables:
        copies += [(s, e, b, table[-6:]) for s, e, b in db.execute(f"select start, end, bytes from {table}")]
api = list(db.execute("select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME order by start"))
marker = "::primitives()" if any("::primitives()" in k[2] for k in kernels) else "exact_predicates::snap"
starts = [k[0] for k in kernels if marker in k[2]]
print(f"{len(kernels)} launches, {len(starts)} steps by {marker}")
if len(starts) < first + 3:
    sys.exit("too few steps")
lo, hi = starts[first], starts[-1]
steps = len(starts) - 1 - first
wall = (hi - lo) / steps
inside = [k for k in kernels if lo <= k[0] < hi]
cinside = [c for c in copies if lo <= c[0] < hi]
busy = []
for s, e, *_ in inside + cinside:
    busy.append((s, e))
busy.sort()
union, at = 0, lo
for s, e in busy:
    if e > at:
        union += e - max(s, at)
        at = e
small = [k for k in inside if k[1] - k[0] < 20000]
print(f"per step: wall {wall / 1e6:.3f} ms, GPU busy {union / steps / 1e6:.3f} ms, gaps {(hi - lo - union) / steps / 1e6:.3f} ms; launches {len(inside) / steps:.1f}, "
      f"small {len(small) / steps:.1f} using {sum(k[1] - k[0] for k in small) / steps / 1e6:.3f} ms; copies/sets {len(cinside) / steps:.1f}, {sum(c[1] - c[0] for c in cinside) / steps / 1e6:.3f} ms, "
      f"{sum(c[2] for c in cinside) / steps / 1e3:.1f} kB")
calls = defaultdict(lambda: [0, 0])
for s, e, n in api:
    if lo <= s < hi:
        calls[names.get(n, str(n))][0] += 1
        calls[names.get(n, str(n))][1] += e - s
print("| API call | per step | ms per step | us per call |")
print("|---|---|---|---|")
for name, (count, t) in sorted(calls.items(), key=lambda kv: -kv[1][1])[:10]:
    print(f"| {name} | {count / steps:.1f} | {t / steps / 1e6:.3f} | {t / count / 1e3:.1f} |")
gaps = []
at = None
for s, e in busy:
    if at is not None and s > at:
        gaps.append(s - at)
    at = max(at or e, e)
gaps.sort()
print(f"gaps per step {len(gaps) / steps:.1f}, median {gaps[len(gaps) // 2] / 1e3:.1f} us, p90 {gaps[int(0.9 * len(gaps))] / 1e3:.1f} us, largest {gaps[-1] / 1e3:.0f} us")
