"""The Kelvin-Helmholtz twin experiment through luna-cpp's hand-written derivatives (rollout binary), static or moving mesh.

The setup is astronomix's (Storcks, Thuerey & Buck 2026, arXiv:2607.18176, sec. 6.2): rho = 1, a tanh shear layer of jump
Delta V = 1 and thickness delta = 0.02 at y = 1/2, Mach 0.3 (P = 6.67 for gamma = 5/3), 256^2 cells. The control p (5 x 2) seeds
the transverse velocity: v_y = sum_{k=2..6} (a_k cos 2 pi k x + b_k sin 2 pi k x) exp(-((y - 1/2) / w)^2), w = 0.04. The truth is
a random p* at 1 % rms of Delta V; the observation is the velocity field at T = 20 t_g (t_g = delta / Delta V); the loss is
L = 1/2 sum_cells |u - u_obs|^2 dV. What cannot match: their box is open in y, ours periodic, so a second, unperturbed layer
sits at y = 0; their scheme is fifth-order WENO-Z with SSPRK4 at an adaptive dt, ours MUSCL-Hancock at a fixed dt. On the moving
mesh the cells move: the observation and the loss are per cell (Lagrangian), and its points start jittered by up to 0.15 of a
cell (the exact lattice has degenerate Voronoi vertices, where the geometry's derivative is undefined); the fields are evaluated at
the generators.

  1. dL/dp at a cold start: one adjoint run, ten tangent runs, central differences (h = 1e-7);
  2. the inversion: L-BFGS-B on the adjoint's gradient from 4 cold starts (p0 ~ N(0, 0.01)); IC error ||v_y(p) - v_y(p*)|| / ||v_y(p*)||;
  3. times per gradient and the device peak.
    python kh_twin.py <rollout binary> <out.npz> <workdir> [--moving] [--n=256] [--starts=4] [--maxiter=60] [--jitter=0.15 moving, 0 static]
"""
import sys
import time

import numpy as np
from scipy.optimize import minimize

from rollout_client import Rollout

GAMMA, DV, DELTA, MACH, W = 5.0 / 3.0, 1.0, 0.02, 0.3, 0.04
P0 = (DV / MACH) ** 2 / GAMMA  # c_s = Delta V / Mach
KS = np.arange(2, 7)
T_G = DELTA / DV


def fields(X):
    """At the points X (N, 2): v_x of the two layers, and B (10, N), the v_y fields of the ten controls (cos, sin per k)."""
    x, y = X[:, 0], X[:, 1]
    vx = 0.5 * DV * (np.tanh((y - 0.5) / DELTA) - np.tanh((y - 1.0) / DELTA) - np.tanh(y / DELTA))
    env = np.exp(-((y - 0.5) / W) ** 2)
    return vx, np.array([f(2 * np.pi * k * x) * env for k in KS for f in (np.cos, np.sin)])


def U0_of(p, vx, B):
    """(N, 4) intensive."""
    vy = p @ B
    return np.stack([np.ones_like(vx), vx, vy, P0 / (GAMMA - 1) + 0.5 * (vx ** 2 + vy ** 2)], axis=1)


def p_bar(U0bar, p, B):
    """dL/dp from dL/dU0 (rho = 1: d(rho v_y) = dv_y, dE = v_y dv_y)."""
    U0bar = U0bar.reshape(-1, 4)
    return B @ (U0bar[:, 2] + U0bar[:, 3] * (p @ B))


def truth(seed=0):
    p = np.random.default_rng(1000 + seed).standard_normal(10)
    return p * 0.01 * DV / np.sqrt(np.sum(p ** 2) / 2)


def fd_scan(binary, work, n, steps, dt, moving, jitter, vx, B, V0, u_obs, r, out):
    """dL/dp at a cold start by the adjoint with the point velocities' derivative (dw) and with their grid steps held (dw = 0),
    against central differences of h = 1e-2 .. 1e-8: which derivative the loss follows at which scale."""
    def loss(p, rr):
        Q = rr.forward(U0_of(p, vx, B))["Q"]
        d = Q[:, 1:3] / Q[:, :1] - u_obs
        Qbar = np.zeros_like(Q)
        Qbar[:, 1:3] = V0[:, None] * d / Q[:, :1]
        Qbar[:, 0] = -V0 * np.sum(d * Q[:, 1:3], axis=1) / Q[:, 0] ** 2
        return 0.5 * np.sum(V0[:, None] * d ** 2), Qbar

    p0 = np.random.default_rng(0).normal(0, 0.01, 10)
    held = Rollout(binary, 2, n, steps, dt, work, moving=moving, tag="khsf", jitter=jitter, steps_fixed=True)
    grads = {}
    for name, rr in (("dw", r), ("held", held)):
        _, Qbar = loss(p0, rr)
        U0bar, _ = rr.adjoint(Qbar)
        grads[name] = p_bar(U0bar, p0, B)
    held.close()
    hs = np.array([1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8])
    res = {}
    for h in hs:
        g = np.array([(loss(p0 + h * e, r)[0] - loss(p0 - h * e, r)[0]) / (2 * h) for e in np.eye(10)])
        res[h] = g
        print(f"  h {h:.0e}: ||g_FD - g_dw|| / ||g_dw|| {np.linalg.norm(g - grads['dw']) / np.linalg.norm(grads['dw']):.2e}, "
              f"||g_FD - g_held|| / ||g_held|| {np.linalg.norm(g - grads['held']) / np.linalg.norm(grads['held']):.2e}", flush=True)
    print(f"  ||g_dw - g_held|| / ||g_dw|| = {np.linalg.norm(grads['dw'] - grads['held']) / np.linalg.norm(grads['dw']):.2e}")
    np.savez(out, hs=hs, g_fd=np.array([res[h] for h in hs]), g_dw=grads["dw"], g_held=grads["held"], p0=p0, n=n, steps=steps, dt=dt)
    r.close()


def main(argv):
    binary, out, work = argv[1:4]
    opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in argv[4:])
    moving, n = "moving" in opts, int(opts.get("n", 256))
    n_starts, maxiter = int(opts.get("starts", 4)), int(opts.get("maxiter", 60))
    jitter = float(opts.get("jitter", 0.15 if moving else 0.0))
    ps = truth()
    T = 20 * T_G
    # dt: the smaller of 0.9 of the rule's at the truth's IC and Courant 0.4 at the largest signal speed; fixed for the run.
    # The fields are evaluated at the generators (jittered on the moving mesh).
    probe = Rollout(binary, 2, n, 1, 1e-6, work, moving=moving, tag="probe", jitter=jitter)
    X0, vol0 = probe.geometry()
    vx, B = fields(X0)
    dt_rule = probe.cfl(U0_of(ps, vx, B))
    probe.close()
    dt_c = 0.4 / n / (np.sqrt(GAMMA * P0) + 0.5 * DV + 0.05)
    # dtfac: the rule's dt drifts below its value at t = 0 as the layer rolls (more on the moving mesh)
    dtfac = float(opts.get("dtfac", 0.7 if moving else 0.9))
    steps = int(np.ceil(T / min(dtfac * dt_rule, dt_c)))
    dt = T / steps
    print(f"{'moving' if moving else 'static'} {n}^2: T = {T}, dt = {dt:.4e} ({steps} steps; rule's dt {dt_rule:.4e}, Courant 0.4 {dt_c:.4e})")
    r = Rollout(binary, 2, n, steps, dt, work, moving=moving, tag="kh", jitter=jitter, steps_fixed="steps-fixed" in opts)
    V0 = vol0  # each cell's initial volume (1 / n^2 on the lattice)
    fin = r.forward(U0_of(ps, vx, B))
    u_obs = fin["Q"][:, 1:3] / fin["Q"][:, :1]
    rho_true = fin["Q"][:, 0] / fin["vol"]
    print(f"truth: forward {fin['ms']:.0f} ms, CFL violations {fin['violations']}")
    if "fd-scan" in opts:
        fd_scan(binary, work, n, steps, dt, moving, jitter, vx, B, V0, u_obs, r, out)
        return

    def loss_bars(Q):
        u = Q[:, 1:3] / Q[:, :1]
        d = u - u_obs
        L = 0.5 * np.sum(V0[:, None] * d ** 2)
        Qbar = np.zeros_like(Q)
        Qbar[:, 1:3] = V0[:, None] * d / Q[:, :1]
        Qbar[:, 0] = -V0 * np.sum(d * Q[:, 1:3], axis=1) / Q[:, 0] ** 2
        return L, Qbar

    stats = dict(fwd=[], adj=[])

    def value_grad(p):
        f = r.forward(U0_of(p, vx, B))
        L, Qbar = loss_bars(f["Q"])
        U0bar, ms = r.adjoint(Qbar)
        stats["fwd"].append(f["ms"])
        stats["adj"].append(ms)
        return L, p_bar(U0bar, p, B)

    res = {}
    # 1. gradient checks at a cold start
    p0 = np.random.default_rng(0).normal(0, 0.01, 10)
    L0, g_adj = value_grad(p0)
    U0 = U0_of(p0, vx, B)
    g_tan, ms_tan = np.zeros(10), []
    for k in range(10):
        dU = np.zeros_like(U0)
        vy = np.tensordot(p0, B, axes=1)
        dU[..., 2] = B[k]
        dU[..., 3] = vy * B[k]
        dQ, ms = r.tangent(U0, dU)
        ms_tan.append(ms)
        f = r.forward(U0)
        _, Qbar = loss_bars(f["Q"])
        g_tan[k] = np.sum(Qbar * dQ)
    h = 1e-7
    g_fd = np.zeros(10)
    for k in range(10):
        e = np.zeros(10)
        e[k] = h
        g_fd[k] = (loss_bars(r.forward(U0_of(p0 + e, vx, B))["Q"])[0] - loss_bars(r.forward(U0_of(p0 - e, vx, B))["Q"])[0]) / (2 * h)
    peak, _ = r.memory()
    res.update(p0=p0, L0=L0, g_adjoint=g_adj, g_tangent=g_tan, g_fd=g_fd, ms_forward=np.median(stats["fwd"]),
               ms_adjoint=np.median(stats["adj"]), ms_tangent=np.median(ms_tan), peak_bytes=peak, steps=steps, dt=dt, n=n,
               moving=moving, p_true=ps)
    sc = np.linalg.norm(g_adj)
    print(f"L(p0) = {L0:.6e}; ||g_adj - g_tan|| / ||g|| = {np.linalg.norm(g_adj - g_tan) / sc:.2e}, "
          f"||g_adj - g_FD|| / ||g|| = {np.linalg.norm(g_adj - g_fd) / sc:.2e}")
    print(f"ms: forward {res['ms_forward']:.0f}, adjoint {res['ms_adjoint']:.0f}, one tangent run {res['ms_tangent']:.0f}; "
          f"device peak {peak / 2**20:.0f} MiB ({peak / n**2:.0f} B/cell, the tape {steps * 32} B/cell of it"
          + (f" + positions {steps * 16}" if moving else "") + ")")
    # 2. the inversion
    hists, finals = [], []
    t0 = time.perf_counter()
    for s in range(n_starts):
        start = np.random.default_rng(s).normal(0, 0.01, 10)
        hist = []

        def f(p):
            L, g = value_grad(p)
            hist.append((L, np.linalg.norm(p - ps) / np.linalg.norm(ps)))
            return L, g

        out_ = minimize(f, start, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, ftol=1e-16, gtol=1e-14))
        hists.append(np.array(hist))
        finals.append(out_.x)
        print(f"  start {s}: L {hist[0][0]:.3e} -> {hist[-1][0]:.3e}, IC error {hist[0][1]:.3f} -> {hist[-1][1]:.2e}, "
              f"{len(hist)} gradients", flush=True)
    res["inversion_wall_s"] = time.perf_counter() - t0
    H = np.full((n_starts, max(len(h) for h in hists), 2), np.nan)
    for k, hh in enumerate(hists):
        H[k, :len(hh)] = hh
    res.update(histories=H, finals=np.array(finals))
    fin_rec = r.forward(U0_of(finals[0], vx, B))
    # per cell (N,): on the static mesh cell i is lattice point i (C order, reshape(n, n)); on the moving one x_end says where
    res.update(rho_true=rho_true, rho_rec=fin_rec["Q"][:, 0] / fin_rec["vol"], x0=X0, jitter=jitter,
               x_end=fin["x"], x_end_rec=fin_rec["x"], vy0_true=np.tensordot(ps, B, axes=1), vy0_rec=np.tensordot(finals[0], B, axes=1),
               ms_forward_all=np.array(stats["fwd"]), ms_adjoint_all=np.array(stats["adj"]))
    r.close()
    np.savez(out, **res)
    print(f"wrote {out}; inversion {res['inversion_wall_s']:.0f} s")


if __name__ == "__main__":
    main(sys.argv)
