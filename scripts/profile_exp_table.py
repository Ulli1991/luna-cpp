"""Medians of the `exp` jobs of scripts/profile_a100.sh, G cell updates/s by variant against base, with a check that the state's hash stayed.

    python3 scripts/profile_exp_table.py <log> ...
"""
import re
import statistics
import sys
from collections import defaultdict

for path in sys.argv[1:]:
    text = open(path).read()
    clock = re.search(r"A100[^\n]*", text)
    data = defaultdict(list)
    for block in re.split(r"^== ", text, flags=re.M)[1:]:
        head = block.split("\n")[0].split()
        th = re.search(r"^throughput_M_per_s: (.*)$", block, re.M)
        if len(head) < 3 or not th:
            continue
        rates = {k: float(v) for k, v in re.findall(r"(\w+)=([\d.e+-]+)", th[1])}
        check = re.search(r"Q=(\w+)", block)
        mem = re.search(r"^memory: phase=steps.*?peak_MB=([\d.]+)", block, re.M)
        data[head[2], head[0]].append((rates, check[1][:8] if check else "", float(mem[1]) if mem else 0))
    print(f"\n{path}\n{clock[0] if clock else ''}")
    print("| mesh | variant | hydro | sweep | fluxes | update | mesh | cells | step | hydro vs base | step vs base | Q |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (mesh, variant), runs in sorted(data.items(), key=lambda kv: (kv[0][0], kv[0][1] != "base", kv[0][1])):
        get = lambda key: statistics.median(r[0][key] for r in runs)  # noqa: E731
        base = data[mesh, "base"]
        b = lambda key: statistics.median(r[0][key] for r in base)  # noqa: E731
        print(f"| {mesh} | {variant} | {get('hydro') / 1e3:.3f} | {get('sweep') / 1e3:.3f} | {get('fluxes') / 1e3:.3f} | {get('update') / 1e3:.3f} | {get('mesh') / 1e3:.3f} | {get('cells') / 1e3:.3f} | {get('step') / 1e3:.3f} | "
              f"{100 * (get('hydro') / b('hydro') - 1):+.1f} % | {100 * (get('step') / b('step') - 1):+.1f} % | {runs[0][1]} |")
