"""Global memory by view: SASS rows of a source report (cuda,sass CSV), each load and store followed back to the constant-bank word that holds a view's base pointer.

    python3 scripts/profile_arrays.py <file.cuda.csv> <cells> <steps in report>

A load's address register comes from IMAD.WIDE or IADD on c[0x0][offset]: that offset names the view within the kernel's functor, and the stride of the IMAD gives its row size.
Printed per kernel and base: instructions, thread-loads per cell, and L2 sectors per cell at 32 B each (no cache: what the threads ask for).
"""
import csv
import re
import sys
from collections import defaultdict

sys.path.insert(0, __file__.rsplit("/", 1)[0])


def short(name):
    if "::Sweep<" in name:
        return "gradients sweep"
    if "::apply<" in name:
        tag = " pass 1" if "TwoPassFlux<(bool)0>" in name else " pass 2" if "TwoPassFlux<(bool)1>" in name else ""
        return ("fluxes" if "ParallelReduce" in name else "update") + tag
    if "::FaceStep" in name:
        return "face step"
    return None


def value(t):
    try:
        return float(t)
    except ValueError:
        return 0.0


rows = defaultdict(list)
func, col = "", {}
for r in csv.reader(open(sys.argv[1])):
    if not r:
        continue
    if r[0] == "Function Name":
        func = r[1]
    elif r[0] == "Line No":
        col = {n: i for i, n in enumerate(r)}
    elif len(r) > 20 and r[2].startswith("0x") and short(func):
        rows[short(func)].append((int(r[2], 16), r[3].strip(), value(r[col["Thread Instructions Executed"]]), value(r[col["L2 Theoretical Sectors Global"]]), r[col["Address Space"]], r[col["Access Operation"]]))
cells, steps = float(sys.argv[2]), float(sys.argv[3])
reg = re.compile(r"R(\d+)")
for name, code in rows.items():
    code.sort()
    base = {}  # register -> (constant offset, stride)
    table = defaultdict(lambda: [0, 0.0, 0.0])
    for addr, text, threads, sectors, space, op in code:
        text = re.sub(r"^@!?P\d\s+", "", text)
        parts = text.split(None, 1)
        if len(parts) < 2:
            continue
        opname, args = parts
        regs = reg.findall(args)
        if space == "Global":
            m = re.search(r"\[R(\d+)\.64", args)
            key = base.get(m[1], ("?", 0)) if m else ("?", 0)
            label = (key[0], key[1], op)
            table[label][0] += 1
            table[label][1] += threads
            table[label][2] += sectors
        elif opname.startswith("IMAD.WIDE") or opname.startswith("IMAD") or opname.startswith("IADD") or opname.startswith("LEA") or opname.startswith("MOV"):
            c = re.search(r"c\[0x0\]\[(0x[0-9a-f]+)\]", args)
            dest = regs[0] if regs else None
            if dest is None:
                continue
            stride = re.search(r"(?:R\d+, )(0x[0-9a-f]+|[0-9]+), ", args)
            if c:
                base[dest] = (c[1], int(stride[1], 0) if stride else 0)
            elif len(regs) > 1 and regs[1] in base:
                base[dest] = base[regs[1]]
            else:
                base.pop(dest, None)
        elif regs:
            base.pop(regs[0], None)
    print(f"\n### {name}")
    print("| base | stride | op | instructions | thread accesses/cell | sectors/cell | B/cell at 32 B |")
    print("|---|---|---|---|---|---|---|")
    for key, (count, threads, sectors) in sorted(table.items(), key=lambda kv: -kv[1][2]):
        print(f"| {key[0]} | {key[1]} | {key[2]} | {count} | {threads / cells / steps:.1f} | {sectors / cells / steps:.1f} | {32 * sectors / cells / steps:.0f} |")
