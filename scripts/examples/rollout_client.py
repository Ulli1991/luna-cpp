"""The rollout binary (src/examples/rollout.cpp) in serve mode, for the optimisers of the 2D and 3D examples.

Cells are the n^D lattice of the periodic unit box in C order (the last axis fastest): an array of shape (n,) * D + (V,) indexed
[i_x, i_y(, i_z)] is the state of the cell at ((i_x + 1/2) / n, ...) (jittered when --moving). V = D + 2: rho, momentum (D),
total energy per volume.
"""
import os
import subprocess

import numpy as np


class Rollout:
    def __init__(self, binary, dim, n, steps, dt, workdir, moving=False, gamma=5.0 / 3.0, courant=0.3, tag="r",
                 jitter=None, steps_fixed=False):
        self.dim, self.n, self.steps, self.dt, self.moving = dim, n, steps, dt, moving
        if jitter is None:
            jitter = 0.15 if moving else 0.0
        self.jitter = jitter
        self.V = dim + 2
        self.N = n ** dim
        os.makedirs(workdir, exist_ok=True)
        self.f = {k: os.path.join(workdir, f"{tag}_{k}.bin") for k in ("u0", "du0", "fin", "bars", "out", "geo")}
        flags = [f"--dim={dim}", f"--n={n}", f"--steps={steps}", f"--dt={dt!r}", f"--gamma={gamma!r}", f"--courant={courant!r}",
                 f"--jitter={jitter!r}"]
        if moving:
            flags.append("--moving")
        if steps_fixed:
            flags.append("--steps-fixed")
        self.p = subprocess.Popen([binary, *flags], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def ask(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        out = self.p.stdout.readline().split()
        if not out or out[0] != "ok":
            raise RuntimeError(f"rollout: {line} -> {out}")
        return out[1:]

    def _write(self, key, a):
        np.ascontiguousarray(a, dtype=np.float64).tofile(self.f[key])

    def forward(self, U0):
        """U0: (n,)*D + (V,) or (N, V), intensive. Returns Q (extensive), x, vol at the end, ms, CFL violations, flips."""
        self._write("u0", U0.reshape(self.N, self.V))
        ans = self.ask(f"forward {self.f['u0']} {self.f['fin']}")
        ms, viol = ans[0], ans[1]
        flips = int(ans[2]) if len(ans) > 2 else 0
        rows = np.fromfile(self.f["fin"]).reshape(self.N, self.V + self.dim + 1)
        return dict(Q=rows[:, :self.V], x=rows[:, self.V:self.V + self.dim], vol=rows[:, -1],
                    ms=float(ms), violations=int(viol), flips=flips)

    def adjoint(self, Qbar, xbar=None, volbar=None):
        """Bars of the last forward's end -> dL/dU0, shape (n,)*D + (V,); ms."""
        bars = np.zeros((self.N, self.V + self.dim + 1))
        bars[:, :self.V] = Qbar
        if xbar is not None:
            bars[:, self.V:self.V + self.dim] = xbar
        if volbar is not None:
            bars[:, -1] = volbar
        self._write("bars", bars)
        (ms,) = self.ask(f"adjoint {self.f['bars']} {self.f['out']}")
        return np.fromfile(self.f["out"]).reshape((self.n,) * self.dim + (self.V,)), float(ms)

    def tangent(self, U0, dU0, full=False):
        """dQ at the end (extensive, cell order) along dU0 (intensive); if full=True, returns dict(dQ, dx, dvol, ms)."""
        self._write("u0", U0.reshape(self.N, self.V))
        self._write("du0", dU0.reshape(self.N, self.V))
        (ms,) = self.ask(f"tangent {self.f['u0']} {self.f['du0']} {self.f['out']}")
        w = self.V + self.dim + 1
        raw = np.fromfile(self.f["out"])
        if raw.size == self.N * w:
            rows = raw.reshape(self.N, w)
            dQ, dx, dvol = rows[:, :self.V], rows[:, self.V:self.V + self.dim], rows[:, -1]
        else:
            dQ = raw.reshape(self.N, self.V)
            dx = np.zeros((self.N, self.dim))
            dvol = np.zeros(self.N)
        if full:
            return dict(dQ=dQ, dx=dx, dvol=dvol, ms=float(ms))
        return dQ, float(ms)

    def cfl(self, U0):
        self._write("u0", U0.reshape(self.N, self.V))
        return float(self.ask(f"cfl {self.f['u0']}")[0])

    def geometry(self):
        """The initial points (N, D) in cell order and their volumes (N,)."""
        self.ask(f"geometry {self.f['geo']}")
        rows = np.fromfile(self.f["geo"]).reshape(self.N, self.dim + 1)
        return rows[:, :self.dim], rows[:, -1]

    def memory(self):
        peak, now = self.ask("memory")
        return int(peak), int(now)

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.write("quit\n")
            self.p.stdin.flush()
            self.p.wait()


def centres(n, dim):
    """Cell-centre coordinate arrays, each (n,)*dim, 'ij' indexing."""
    c = (np.arange(n) + 0.5) / n
    return np.meshgrid(*([c] * dim), indexing="ij")
