"""probe-fp32: L1 per test and preset, and the cellwise difference float - double. python analyse.py <run dir>"""
import glob, os, re, subprocess, sys
import numpy as np

d = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
P = ["double", "geo32", "mixed", "low"]
py = sys.executable


def norm(problem, f, nx, amp):
    out = subprocess.run([py, f"{here}/norm3d_fp32.py", problem, f, str(nx), f"--amp={amp}"], capture_output=True, text=True).stdout
    return [float(v) for v in out.split("| avg ")[1].split("|")[0].split()]


print("## 3D sound and vortex: L1 of rho, |v|, P against exact cell averages (norm3d avg); diff = sum V|rho - rho_double| / sum V (sound: / amp)")
for amp in ["1e-3", "1e-6"]:
    for nx in [64, 128]:
        for m in ["static", "moving"]:
            base = None
            for p in P:
                f = f"{d}/sound_{amp}_{nx}_{m}_{p}.npy"
                if not os.path.exists(f): continue
                a = np.load(f); l1 = norm("sound", f, nx, amp)
                if p == "double": base = a
                diff = (a[:, 6] * abs(a[:, 7] - base[:, 7])).sum() / a[:, 6].sum() / float(amp)
                print(f"sound amp={amp} nx={nx} {m} {p}: L1/amp rho={l1[0]/float(amp):.4e} v={l1[1]/float(amp):.4e} P={l1[2]/float(amp):.4e} diff/amp={diff:.3e}")
for nx in [64, 128]:
    for m in ["static", "moving"]:
        base = None
        for p in P:
            f = f"{d}/vortex_{nx}_{m}_{p}.npy"
            if not os.path.exists(f): continue
            a = np.load(f); l1 = norm("vortex", f, nx, 0.1)
            if p == "double": base = a
            diff = (a[:, 6] * abs(a[:, 7] - base[:, 7])).sum() / a[:, 6].sum()
            print(f"vortex nx={nx} {m} {p}: L1 rho={l1[0]:.4e} v={l1[1]:.4e} P={l1[2]:.4e} diff={diff:.3e}")

print("\n## 2D moving-lattice sound wave, amplitude 1e-8: L1/amp (exact polygon averages); diff/amp vs double")
lines = [l for l in open(f"{d}/twod.out") if l.startswith("wave2d:")]
for l in lines:
    print(l.strip())
for n in [32, 64, 128, 256]:
    for m in ["static", "moving"]:
        base = None
        for p in P:
            f = f"{d}/wave2d_1e-8_{n}_{m}_{p}.npy"
            if not os.path.exists(f): continue
            a = np.load(f)
            if p == "double": base = a
            print(f"wave2d n={n} {m} {p}: diff/amp={(a[:, 2] * abs(a[:, 3] - base[:, 3])).sum() / a[:, 2].sum() / 1e-8:.3e}")

print("\n## KH 2D: final mode amplitude M, max; rho diff vs double")
for n in [256, 512]:
    for m in ["static", "moving"]:
        base = None
        for p in P:
            f = f"{d}/kh_{n}_{m}_{p}"
            if not os.path.exists(f + ".bin"): continue
            a = np.fromfile(f + ".bin").reshape(-1, 7)
            s = np.loadtxt(f + ".txt")
            if p == "double": base = a
            print(f"kh n={n} {m} {p}: t={s[-1,0]:.3f} M={s[-1,1]:.6e} rho_diff={(a[:, 4] * abs(a[:, 5] - base[:, 5])).sum() / a[:, 4].sum():.3e} rho_diff_max={abs(a[:, 5] - base[:, 5]).max():.3e}")

print("\n## Sedov 128^3: field L1 (sedov_field_l1.py)")
for m in ["static", "moving"]:
    for p in P:
        r = f"{d}/sedov128_{m}_{p}"
        if not os.path.isdir(r): continue
        out = subprocess.run([py, f"{here}/../scripts/sedov_field_l1.py", r], capture_output=True, text=True,
                             env=dict(os.environ, PYTHONPATH="/raven/u/uli/LUNA/src"))
        print(f"sedov {m} {p}: {out.stdout.strip()} {out.stderr.strip()[-300:]}")
