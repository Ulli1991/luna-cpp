"""The Kelvin-Helmholtz twin experiment through luna-cpp's hand-written derivatives (rollout binary), static or moving mesh.

The setup is astronomix's (Storcks, Thuerey & Buck 2026, arXiv:2607.18176, sec. 6.2): rho = 1, a tanh shear layer of jump
Delta V = 1 and thickness delta = 0.02 at y = 1/2, Mach 0.3 (P = 6.67 for gamma = 5/3), 256^2 cells. The control p (5 x 2) seeds
the transverse velocity: v_y = sum_{k=2..6} (a_k cos 2 pi k x + b_k sin 2 pi k x) exp(-((y - 1/2) / w)^2), w = 0.04. The truth is
a random p* at 1 % rms of Delta V; the observation is the velocity field at T = 20 t_g (t_g = delta / Delta V); the loss is
L = 1/2 sum_cells |u - u_obs|^2 dV. What cannot match: their box is open in y, ours periodic, so a second, unperturbed layer
sits at y = 0; their scheme is fifth-order WENO-Z with SSPRK4 at an adaptive dt, ours MUSCL-Hancock at a fixed dt. On the moving
mesh the cells move: the observation and the loss are either per cell (Lagrangian) or Eulerian via periodic bilinear (CIC)
momentum splatting onto the n x n grid (differentiating w.r.t. both Q and x), and its points start jittered by up to 0.15 of a
cell (the exact lattice has degenerate Voronoi vertices, where the geometry's derivative is undefined); the fields are evaluated at
the generators.

  1. dL/dp at a cold start: one adjoint run, ten tangent runs, central differences (h = 1e-7, plus h scan on moving);
  2. the inversion from 4 cold starts (p0 ~ N(0, 0.01)) using adjoint gradients:
     - static: L-BFGS-B;
     - moving: L-BFGS-B, with cosine-decayed Adam fallback + L-BFGS-B polish if Wolfe line search stalls early on a grid-snap kink;
  3. times per gradient, total Delaunay flips, and the device peak.
    python kh_twin.py <rollout binary> <out.npz> <workdir> [--moving] [--n=256] [--starts=4] [--maxiter=60] [--loss=lagrangian|cic]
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


def cic_splat_vec(vec, xy, n):
    """Periodic bilinear (CIC) splatting of cell extensive vector vec (N, C) at xy (N, 2) onto an (n, n, C) field."""
    g = xy * n - 0.5
    i0 = np.floor(g).astype(np.int64)
    f = g - i0
    i0 %= n
    i1 = (i0 + 1) % n
    fx, fy = f[:, 0], f[:, 1]
    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy
    out = np.zeros((n, n, vec.shape[1]), dtype=np.float64)
    np.add.at(out, (i0[:, 0], i0[:, 1]), vec * w00[:, None])
    np.add.at(out, (i1[:, 0], i0[:, 1]), vec * w10[:, None])
    np.add.at(out, (i0[:, 0], i1[:, 1]), vec * w01[:, None])
    np.add.at(out, (i1[:, 0], i1[:, 1]), vec * w11[:, None])
    return (n * n) * out, (i0, i1, fx, fy, w00, w10, w01, w11)


def cic_splat_vec_adjoint(outbar, vec, cache, n):
    """Exact transpose of cic_splat_vec w.r.t. vec (N, C) and xy (N, 2)."""
    i0, i1, fx, fy, w00, w10, w01, w11 = cache
    s = (n * n) * outbar
    c00 = s[i0[:, 0], i0[:, 1]]
    c10 = s[i1[:, 0], i0[:, 1]]
    c01 = s[i0[:, 0], i1[:, 1]]
    c11 = s[i1[:, 0], i1[:, 1]]
    vecbar = c00 * w00[:, None] + c10 * w10[:, None] + c01 * w01[:, None] + c11 * w11[:, None]
    xb = n * np.sum(vec * ((c10 - c00) * (1.0 - fy)[:, None] + (c11 - c01) * fy[:, None]), axis=1)
    yb = n * np.sum(vec * ((c01 - c00) * (1.0 - fx)[:, None] + (c11 - c10) * fx[:, None]), axis=1)
    return vecbar, np.stack([xb, yb], axis=1)


def cic_splat_vec_tangent(vec, dvec, dxy, cache, n):
    """Exact tangent of cic_splat_vec along (dvec, dxy)."""
    i0, i1, fx, fy, w00, w10, w01, w11 = cache
    dfx, dfy = n * dxy[:, 0], n * dxy[:, 1]
    dw00 = -dfx * (1.0 - fy) - (1.0 - fx) * dfy
    dw10 = dfx * (1.0 - fy) - fx * dfy
    dw01 = -dfx * fy + (1.0 - fx) * dfy
    dw11 = dfx * fy + fx * dfy
    dout = np.zeros((n, n, vec.shape[1]), dtype=np.float64)
    np.add.at(dout, (i0[:, 0], i0[:, 1]), dvec * w00[:, None] + vec * dw00[:, None])
    np.add.at(dout, (i1[:, 0], i0[:, 1]), dvec * w10[:, None] + vec * dw10[:, None])
    np.add.at(dout, (i0[:, 0], i1[:, 1]), dvec * w01[:, None] + vec * dw01[:, None])
    np.add.at(dout, (i1[:, 0], i1[:, 1]), dvec * w11[:, None] + vec * dw11[:, None])
    return (n * n) * dout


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


# The controls seed the KH transverse velocity around 1 % rms of Delta V (|p*_k| <= 0.0081); keep L-BFGS-B trial steps
# within [-0.08, 0.08] so an aggressive Wolfe extrapolation cannot launch a supersonic Mach > 1 blowup that collapses two
# Voronoi generators onto the same 2^-52 grid point.
P_BOUNDS = [(-0.08, 0.08)] * 10


def run_inversion(value_grad, start, ps, maxiter, moving, adam_steps=45, adam_lr=2.5e-3):
    """Adjoint-only inversion: L-BFGS-B on static; cosine-decayed Adam + bounded L-BFGS-B polish on moving Voronoi."""
    hist = []
    p_norm = np.linalg.norm(ps)
    best_L = [np.inf]
    best_ic = [np.inf]
    best_p = [start.copy()]

    def eval_f(p):
        L, g = value_grad(p)
        ic = float(np.linalg.norm(p - ps) / p_norm)
        hist.append((L, ic))
        if L < best_L[0]:
            best_L[0] = L
            best_ic[0] = ic
            best_p[0] = p.copy()
        return L, g

    if not moving:
        minimize(eval_f, start.copy(), jac=True, method="L-BFGS-B", bounds=P_BOUNDS,
                 options=dict(maxiter=maxiter, ftol=1e-22, gtol=1e-15))
        return np.array(hist), best_p[0]

    # Phase 1: cosine-decayed Adam moves reliably across 2^-52 grid-snap kinks into the smooth quadratic basin around p*
    p = np.clip(start.copy(), -0.08, 0.08)
    m = np.zeros_like(p)
    v = np.zeros_like(p)
    b1, b2, eps = 0.85, 0.99, 1e-12
    for t in range(1, adam_steps + 1):
        L_cur, g = eval_f(p)
        if best_L[0] < 1e-8:
            break
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * (g * g)
        mh = m / (1.0 - b1 ** t)
        vh = v / (1.0 - b2 ** t)
        lr_t = adam_lr * (0.12 + 0.88 * 0.5 * (1.0 + np.cos(np.pi * (t - 1) / max(adam_steps - 1, 1))))
        p = np.clip(p - lr_t * mh / (np.sqrt(vh) + eps), -0.08, 0.08)

    # Phase 2: bounded L-BFGS-B polish inside the quadratic basin
    lbfgs_cap = max(25, maxiter)
    if best_L[0] > 1e-16:
        minimize(eval_f, best_p[0].copy(), jac=True, method="L-BFGS-B", bounds=P_BOUNDS,
                 options=dict(maxiter=lbfgs_cap, maxls=15, ftol=1e-20, gtol=1e-15))

    return np.array(hist), best_p[0]


def main(argv):
    binary, out, work = argv[1:4]
    opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in argv[4:])
    moving, n = "moving" in opts, int(opts.get("n", 256))
    n_starts, maxiter = int(opts.get("starts", 4)), int(opts.get("maxiter", 60))
    jitter = float(opts.get("jitter", 0.15 if moving else 0.0))
    loss_mode = opts.get("loss", "lagrangian") or "lagrangian"
    adam_steps = int(opts.get("adam-steps", 45))
    adam_lr = float(opts.get("adam-lr", 2.5e-3))
    ps = truth()
    T = 20 * T_G
    probe = Rollout(binary, 2, n, 1, 1e-6, work, moving=moving, tag="probe", jitter=jitter)
    X0, vol0 = probe.geometry()
    vx, B = fields(X0)
    dt_rule = probe.cfl(U0_of(ps, vx, B))
    probe.close()
    dt_c = 0.4 / n / (np.sqrt(GAMMA * P0) + 0.5 * DV + 0.05)
    dtfac = float(opts.get("dtfac", 0.7 if moving else 0.9))
    steps = int(np.ceil(T / min(dtfac * dt_rule, dt_c)))
    dt = T / steps
    print(f"{'moving' if moving else 'static'} {n}^2 (loss={loss_mode}): T = {T}, dt = {dt:.4e} ({steps} steps; rule's dt {dt_rule:.4e}, Courant 0.4 {dt_c:.4e})")
    r = Rollout(binary, 2, n, steps, dt, work, moving=moving, tag="kh", jitter=jitter, steps_fixed="steps-fixed" in opts)
    V0 = vol0
    fin = r.forward(U0_of(ps, vx, B))
    u_obs = fin["Q"][:, 1:3] / fin["Q"][:, :1]
    rho_true = fin["Q"][:, 0] / fin["vol"]
    flips_truth = fin["flips"]
    if moving and loss_mode == "cic":
        mom_obs, _ = cic_splat_vec(fin["Q"][:, 1:3], fin["x"], n)
    print(f"truth: forward {fin['ms']:.0f} ms, CFL violations {fin['violations']}, flips {flips_truth}")
    if "fd-scan" in opts:
        fd_scan(binary, work, n, steps, dt, moving, jitter, vx, B, V0, u_obs, r, out)
        return

    def loss_bars_state(f):
        Q = f["Q"]
        if moving and loss_mode == "cic":
            mom, cache = cic_splat_vec(Q[:, 1:3], f["x"], n)
            d = mom - mom_obs
            L = 0.5 * float(np.mean(np.sum(d ** 2, axis=-1)))
            mombar = d / (n * n)
            q12bar, xbar = cic_splat_vec_adjoint(mombar, Q[:, 1:3], cache, n)
            Qbar = np.zeros_like(Q)
            Qbar[:, 1:3] = q12bar
            return L, Qbar, xbar
        u = Q[:, 1:3] / Q[:, :1]
        d = u - u_obs
        L = 0.5 * float(np.sum(V0[:, None] * d ** 2))
        Qbar = np.zeros_like(Q)
        Qbar[:, 1:3] = V0[:, None] * d / Q[:, :1]
        Qbar[:, 0] = -V0 * np.sum(d * Q[:, 1:3], axis=1) / Q[:, 0] ** 2
        return L, Qbar, None

    stats = dict(fwd=[], adj=[], flips=[])

    def value_grad(p):
        f = r.forward(U0_of(p, vx, B))
        L, Qbar, xbar = loss_bars_state(f)
        U0bar, ms = r.adjoint(Qbar, xbar=xbar)
        stats["fwd"].append(f["ms"])
        stats["adj"].append(ms)
        stats["flips"].append(f["flips"])
        return L, p_bar(U0bar, p, B)

    res = {}
    # 1. gradient checks at a cold start
    p0 = np.random.default_rng(0).normal(0, 0.01, 10)
    L0, g_adj = value_grad(p0)
    U0 = U0_of(p0, vx, B)
    f_p0 = r.forward(U0)
    _, Qbar_p0, xbar_p0 = loss_bars_state(f_p0)
    g_tan, ms_tan = np.zeros(10), []
    for k in range(10):
        dU = np.zeros_like(U0)
        vy = p0 @ B
        dU[:, 2] = B[k]
        dU[:, 3] = vy * B[k]
        if moving and xbar_p0 is not None:
            t_out = r.tangent(U0, dU, full=True)
            ms_tan.append(t_out["ms"])
            g_tan[k] = float(np.sum(Qbar_p0 * t_out["dQ"]) + np.sum(xbar_p0 * t_out["dx"]))
        else:
            dQ, ms = r.tangent(U0, dU)
            ms_tan.append(ms)
            g_tan[k] = float(np.sum(Qbar_p0 * dQ))

    h = 1e-7
    g_fd = np.zeros(10)
    for k in range(10):
        e = np.zeros(10)
        e[k] = h
        g_fd[k] = (loss_bars_state(r.forward(U0_of(p0 + e, vx, B)))[0]
                   - loss_bars_state(r.forward(U0_of(p0 - e, vx, B)))[0]) / (2 * h)

    e_dir = g_adj / np.linalg.norm(g_adj)
    fd_hs = np.array([1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5, 1e-6, 1e-7])
    fd_dir = np.array([(loss_bars_state(r.forward(U0_of(p0 + hh * e_dir, vx, B)))[0]
                        - loss_bars_state(r.forward(U0_of(p0 - hh * e_dir, vx, B)))[0]) / (2 * hh) for hh in fd_hs])
    slope_adj = float(g_adj @ e_dir)

    # 1-step exact FD certificate (with grid steps held so h = 1e-7 crosses zero grid-snap boundaries)
    r1 = Rollout(binary, 2, n, 1, dt, work, moving=moving, tag="kh1", jitter=jitter, steps_fixed=moving)
    f1_obs = r1.forward(U0_of(ps, vx, B))
    u1_obs = f1_obs["Q"][:, 1:3] / f1_obs["Q"][:, :1]
    if moving and loss_mode == "cic":
        mom1_obs, _ = cic_splat_vec(f1_obs["Q"][:, 1:3], f1_obs["x"], n)

    def loss1(f1):
        Q1 = f1["Q"]
        if moving and loss_mode == "cic":
            mom1, cache1 = cic_splat_vec(Q1[:, 1:3], f1["x"], n)
            d1 = mom1 - mom1_obs
            L1 = 0.5 * float(np.mean(np.sum(d1 ** 2, axis=-1)))
            q12bar1, xbar1 = cic_splat_vec_adjoint(d1 / (n * n), Q1[:, 1:3], cache1, n)
            Qbar1_ = np.zeros_like(Q1)
            Qbar1_[:, 1:3] = q12bar1
            return L1, Qbar1_, xbar1
        u = Q1[:, 1:3] / Q1[:, :1]
        d = u - u1_obs
        Qbar = np.zeros_like(Q1)
        Qbar[:, 1:3] = V0[:, None] * d / Q1[:, :1]
        Qbar[:, 0] = -V0 * np.sum(d * Q1[:, 1:3], axis=1) / Q1[:, 0] ** 2
        return 0.5 * float(np.sum(V0[:, None] * d ** 2)), Qbar, None

    f1_0 = r1.forward(U0)
    _, Qbar1, xbar1 = loss1(f1_0)
    U0bar1, _ = r1.adjoint(Qbar1, xbar=xbar1)
    g1_adj = p_bar(U0bar1, p0, B)
    g1_tan = np.zeros(10)
    for k in range(10):
        dU = np.zeros_like(U0)
        vy = p0 @ B
        dU[:, 2] = B[k]
        dU[:, 3] = vy * B[k]
        if moving and xbar1 is not None:
            t1_out = r1.tangent(U0, dU, full=True)
            g1_tan[k] = float(np.sum(Qbar1 * t1_out["dQ"]) + np.sum(xbar1 * t1_out["dx"]))
        else:
            dQ1, _ = r1.tangent(U0, dU)
            g1_tan[k] = float(np.sum(Qbar1 * dQ1))
    h1 = 1e-7
    g1_fd = np.array([(loss1(r1.forward(U0_of(p0 + h1 * e, vx, B)))[0]
                       - loss1(r1.forward(U0_of(p0 - h1 * e, vx, B)))[0]) / (2 * h1) for e in np.eye(10)])
    r1.close()
    rel_1step_dot = float(np.linalg.norm(g1_adj - g1_tan) / np.linalg.norm(g1_adj))
    rel_1step_fd = float(np.linalg.norm(g1_adj - g1_fd) / np.linalg.norm(g1_adj))

    peak, _ = r.memory()
    res.update(p0=p0, L0=L0, g_adjoint=g_adj, g_tangent=g_tan, g_fd=g_fd,
               fd_hs=fd_hs, fd_dir=fd_dir, slope_adj=slope_adj,
               g1_adjoint=g1_adj, g1_tangent=g1_tan, g1_fd=g1_fd,
               rel_1step_dot=rel_1step_dot, rel_1step_fd=rel_1step_fd,
               ms_forward=np.median(stats["fwd"]), ms_adjoint=np.median(stats["adj"]), ms_tangent=np.median(ms_tan),
               flips_truth=flips_truth, flips_median=float(np.median(stats["flips"])),
               peak_bytes=peak, steps=steps, dt=dt, n=n, moving=moving, p_true=ps, loss_mode=loss_mode)
    sc = np.linalg.norm(g_adj)
    print(f"L(p0) = {L0:.6e}; full {steps}-step ||g_adj - g_tan|| / ||g|| = {np.linalg.norm(g_adj - g_tan) / sc:.2e}, "
          f"||g_adj - g_FD(1e-7)|| / ||g|| = {np.linalg.norm(g_adj - g_fd) / sc:.2e}; "
          f"1-step dot = {rel_1step_dot:.2e}, 1-step FD = {rel_1step_fd:.2e}")
    print(f"ms: forward {res['ms_forward']:.0f}, adjoint {res['ms_adjoint']:.0f}, one tangent run {res['ms_tangent']:.0f}; "
          f"flips/rollout {flips_truth}; device peak {peak / 2**20:.0f} MiB ({peak / n**2:.0f} B/cell)")

    # 2. the inversion
    hists, finals = [], []
    t0 = time.perf_counter()
    for s in range(n_starts):
        start = np.random.default_rng(s).normal(0, 0.01, 10)
        hh, p_best = run_inversion(value_grad, start, ps, maxiter, moving, adam_steps=adam_steps, adam_lr=adam_lr)
        hists.append(hh)
        finals.append(p_best)
        best_idx = int(np.argmin(hh[:, 0]))
        print(f"  start {s}: L {hh[0, 0]:.3e} -> {hh[best_idx, 0]:.3e}, IC error {hh[0, 1]:.3f} -> {hh[best_idx, 1]:.2e}, "
              f"{len(hh)} evals", flush=True)
    res["inversion_wall_s"] = time.perf_counter() - t0
    H = np.full((n_starts, max(len(hh) for hh in hists), 2), np.nan)
    for k, hh in enumerate(hists):
        H[k, :len(hh)] = hh
    res.update(histories=H, finals=np.array(finals))
    best_start = int(np.argmin([np.linalg.norm(fp - ps) for fp in finals]))
    fin_rec = r.forward(U0_of(finals[best_start], vx, B))
    res.update(best_start=best_start, rho_true=rho_true, rho_rec=fin_rec["Q"][:, 0] / fin_rec["vol"],
               u_end_true=u_obs, u_end_rec=fin_rec["Q"][:, 1:3] / fin_rec["Q"][:, :1],
               vol_true=fin["vol"], vol_rec=fin_rec["vol"], x0=X0, jitter=jitter,
               x_end=fin["x"], x_end_rec=fin_rec["x"],
               vy0_true=ps @ B, vy0_rec=finals[best_start] @ B,
               ms_forward_all=np.array(stats["fwd"]), ms_adjoint_all=np.array(stats["adj"]),
               flips_all=np.array(stats["flips"]))
    r.close()
    np.savez(out, **res)
    print(f"wrote {out}; inversion {res['inversion_wall_s']:.0f} s")


if __name__ == "__main__":
    main(sys.argv)
