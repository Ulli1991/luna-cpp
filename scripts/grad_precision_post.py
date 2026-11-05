"""What grad_precision_a100.sh left: end states against the double run of the same job, cell by cell (same id).

    python scripts/grad_precision_post.py wave <a.npy> <default.npy>      L1 and Linf of rho, |v|, P of a - default, V weighted
    python scripts/grad_precision_post.py snap <run dir> <default run dir>  the same for snapshots; cells by id; also peak rho, smallest rho and P

Static runs share the mesh; moving runs' cells differ slightly, the sum is by id, which measures the runs' difference at the same index.
"""
import glob
import sys

import h5py
import numpy as np


def scalars(a, b, V):
    w = V / V.sum()
    e = [np.abs(a[0] - b[0]), np.sqrt(((a[1:4] - b[1:4]) ** 2).sum(axis=0)), np.abs(a[4] - b[4])]
    return " ".join(f"{(x * w).sum():.3e}" for x in e), " ".join(f"{x.max():.3e}" for x in e)


if sys.argv[1] == "wave":
    a, b = np.load(sys.argv[2]), np.load(sys.argv[3])
    l1, li = scalars(a[:, 7:12].T, b[:, 7:12].T, b[:, 6])
    print(f"{sys.argv[2].split('/')[-1]} minus default: L1 rho v P {l1} | Linf {li}")
else:
    def load(root):
        with h5py.File(sorted(glob.glob(root + "/snapdir_*/*.hdf5"))[-1], "r") as f:
            c = f["cells"]
            return np.stack([c[k][...] for k in ("density", "velocity_x", "velocity_y", "velocity_z", "pressure")]), c["volume"][...]
    a, V = load(sys.argv[2])
    b, _ = load(sys.argv[3])
    l1, li = scalars(a, b, V)
    print(f"{sys.argv[2].split('/')[-1]} minus default: L1 rho v P {l1} | Linf {li} | rel Linf rho P {(np.abs(a[0] - b[0]) / b[0]).max():.3e} {(np.abs(a[4] - b[4]) / b[4]).max():.3e}"
          f" | peak rho {a[0].max():.6g} default {b[0].max():.6g} | min rho {a[0].min():.4g} min P {a[4].min():.4g} default {b[4].min():.4g}")
