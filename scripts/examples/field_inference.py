"""Field-level inference: the whole initial velocity field, optimised so the column density at t_end shows a picture, through
luna-cpp's hand-written adjoint (rollout binary), 3D moving Voronoi or static mesh (or 2D).

After astronomix's field-level inference example (Storcks, Thuerey & Buck 2026, arXiv:2607.18176 sec. 6.3, and its docs notebook:
32^3, 3 x 32^3 = 98 304 velocity controls; 64^3, 3 x 64^3 = 786 432 velocity controls). Our setup, in code units: periodic
unit box, rho = 1, P = 1/gamma (c_s = 1), gamma = 5/3; the starting velocity is a random field of wavenumbers 1 <= |k| <= 2
(seeded) at rms Mach 3.5; density and pressure stay fixed, the velocity is the control; t_end = L / (2 v_rms).
On a moving 3D Voronoi mesh, each Lagrangian cell i carries final mass m_i = Q_{i,0} and final generator position x_i in [0, 1)^3;
the (x, y) column density Sigma(I, J) = n^2 sum_i m_i W_CIC(x_i - X_I, y_i - Y_J) is differentiable in both Q_{i,0} and (x_i, y_i),
conserving total mass mean(Sigma) = sum_i m_i = 1 identically.
    python field_inference.py <rollout binary> <out.npz> <workdir> [--moving] [--n=32] [--iters=150] [--lr=0.05] [--dim=3] [--word=LUNA]
"""
import sys
import time

import numpy as np

from rollout_client import Rollout
from blast_emergence import render

GAMMA, MACH = 5.0 / 3.0, 3.5


def velocity_modes(dim, seed=7):
    """Low-k Fourier modes (1 <= |k| <= 2) for smooth generator-evaluated initial supersonic velocity field."""
    rng = np.random.default_rng(seed)
    ks = []
    grid = range(-2, 3)
    if dim == 3:
        for kx in grid:
            for ky in grid:
                for kz in grid:
                    k2 = kx * kx + ky * ky + kz * kz
                    if 1 <= k2 <= 4:
                        ks.append((kx, ky, kz))
    else:
        for kx in grid:
            for ky in grid:
                k2 = kx * kx + ky * ky
                if 1 <= k2 <= 4:
                    ks.append((kx, ky))
    ks = np.array(ks, dtype=np.float64)
    amps_c = rng.standard_normal((dim, len(ks)))
    amps_s = rng.standard_normal((dim, len(ks)))
    return ks, amps_c, amps_s


def velocity_at(X, n, dim, seed=7):
    """Smooth random field of 1 <= |k| <= 2 evaluated at generator positions X (N, dim), scaled to rms Mach MACH."""
    ks, amps_c, amps_s = velocity_modes(dim, seed=seed)
    phase = 2.0 * np.pi * (X @ ks.T)  # (N, M)
    cos_p, sin_p = np.cos(phase), np.sin(phase)
    v = amps_c @ cos_p.T + amps_s @ sin_p.T  # (dim, N)
    v = v * (MACH / np.sqrt(np.mean(np.sum(v ** 2, axis=0))))
    return v.reshape((dim,) + (n,) * dim)


def cic_project(m, xy, n):
    """Periodic bilinear (CIC) splatting of cell masses m (N,) at xy (N, 2) onto an (n, n) column-density grid."""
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
    col = np.zeros((n, n), dtype=np.float64)
    np.add.at(col, (i0[:, 0], i0[:, 1]), m * w00)
    np.add.at(col, (i1[:, 0], i0[:, 1]), m * w10)
    np.add.at(col, (i0[:, 0], i1[:, 1]), m * w01)
    np.add.at(col, (i1[:, 0], i1[:, 1]), m * w11)
    return (n * n) * col, (i0, i1, fx, fy, w00, w10, w01, w11)


def cic_adjoint(colbar, m, cache, n):
    """Exact transpose of cic_project w.r.t. m (N,) and xy (N, 2)."""
    i0, i1, fx, fy, w00, w10, w01, w11 = cache
    s = (n * n) * colbar
    c00 = s[i0[:, 0], i0[:, 1]]
    c10 = s[i1[:, 0], i0[:, 1]]
    c01 = s[i0[:, 0], i1[:, 1]]
    c11 = s[i1[:, 0], i1[:, 1]]
    mbar = c00 * w00 + c10 * w10 + c01 * w01 + c11 * w11
    xb = n * m * ((c10 - c00) * (1.0 - fy) + (c11 - c01) * fy)
    yb = n * m * ((c01 - c00) * (1.0 - fx) + (c11 - c10) * fx)
    return mbar, np.stack([xb, yb], axis=1)


def cic_tangent(m, dm, dxy, cache, n):
    """Exact tangent of cic_project along (dm, dxy)."""
    i0, i1, fx, fy, w00, w10, w01, w11 = cache
    dfx, dfy = n * dxy[:, 0], n * dxy[:, 1]
    dw00 = -dfx * (1.0 - fy) - (1.0 - fx) * dfy
    dw10 = dfx * (1.0 - fy) - fx * dfy
    dw01 = -dfx * fy + (1.0 - fx) * dfy
    dw11 = dfx * fy + fx * dfy
    dcol = np.zeros((n, n), dtype=np.float64)
    np.add.at(dcol, (i0[:, 0], i0[:, 1]), dm * w00 + m * dw00)
    np.add.at(dcol, (i1[:, 0], i0[:, 1]), dm * w10 + m * dw10)
    np.add.at(dcol, (i0[:, 0], i1[:, 1]), dm * w01 + m * dw01)
    np.add.at(dcol, (i1[:, 0], i1[:, 1]), dm * w11 + m * dw11)
    return (n * n) * dcol


def main(argv):
    binary, out, work = argv[1:4]
    opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in argv[4:])
    moving = "moving" in opts
    n = int(opts.get("n", 32))
    iters = int(opts.get("iters", 150))
    lr = float(opts.get("lr", 0.05))
    dim = int(opts.get("dim", 3))
    word = opts.get("word", "LUNA")
    jitter = float(opts.get("jitter", 0.15 if moving else 0.0))
    dtfac = float(opts.get("dtfac", 0.25 if moving else 0.9))
    contrast = float(opts.get("contrast", 0.05 if moving else 0.01))
    N = n ** dim
    P0 = 1.0 / GAMMA
    t_end = 0.5 / MACH

    def U0_of(v):
        U = np.zeros((n,) * dim + (dim + 2,))
        U[..., 0] = 1.0
        for a in range(dim):
            U[..., 1 + a] = v[a]
        U[..., -1] = P0 / (GAMMA - 1) + 0.5 * np.sum(v ** 2, axis=0)
        return U

    probe = Rollout(binary, dim, n, 1, 1e-6, work, moving=moving, tag="probe", jitter=jitter)
    X0, vol0 = probe.geometry()
    v0 = velocity_at(X0, n, dim) if moving else velocity_at(X0, n, dim)
    dt_rule = probe.cfl(U0_of(v0))
    probe.close()
    steps = int(np.ceil(t_end / (dtfac * dt_rule)))
    if "steps" in opts:
        steps = int(opts["steps"])
    dt = t_end / steps

    img = render(n, word, 0.0, 1.0)
    tgt = 1.0 + contrast * img
    tgt = tgt / tgt.mean()  # total box mass = sum_i V0_i * 1 = 1

    r = Rollout(binary, dim, n, steps, dt, work, moving=moving, tag="fli", jitter=jitter, steps_fixed="steps-fixed" in opts)
    print(f"{'moving' if moving else 'static'} {dim}D {n}^{dim}: {dim * N} velocity controls, t_end {t_end:.4f}, "
          f"{steps} steps of dt {dt:.4e} (rule's dt {dt_rule:.4e}, contrast {contrast})", flush=True)

    def column_and_bars(f):
        if moving:
            m = f["Q"][:, 0]
            col, cache = cic_project(m, f["x"][:, :2], n)
            d = col - tgt
            L = float(np.mean(d ** 2))
            colbar = 2.0 * d / d.size
            mbar, xybar = cic_adjoint(colbar, m, cache, n)
            Qbar = np.zeros_like(f["Q"])
            Qbar[:, 0] = mbar
            xbar = np.zeros_like(f["x"])
            xbar[:, :2] = xybar
            return col, L, Qbar, xbar, cache
        else:
            rho = (f["Q"][:, 0] / f["vol"]).reshape((n,) * dim)
            col = rho.sum(axis=-1) / n if dim == 3 else rho
            d = col - tgt
            L = float(np.mean(d ** 2))
            colbar = 2.0 * d / d.size
            rhobar = np.broadcast_to(colbar[..., None] / n, rho.shape) if dim == 3 else colbar
            Qbar = np.zeros_like(f["Q"])
            Qbar[:, 0] = rhobar.reshape(N) / f["vol"]
            return col, L, Qbar, None, None

    def value_grad(v):
        f = r.forward(U0_of(v))
        col, L, Qbar, xbar, _ = column_and_bars(f)
        U0bar, ms = r.adjoint(Qbar, xbar=xbar)
        g = np.array([U0bar[..., 1 + a] + U0bar[..., -1] * v[a] for a in range(dim)])  # rho = 1
        return L, g, f["ms"], ms, f["violations"], f["flips"], col, f

    v = v0.copy()
    L0, g0, ms_f0, ms_a0, viol0, flips0, col0, f0 = value_grad(v)
    x_init_end = f0["x"].copy()
    rho_init_end = (f0["Q"][:, 0] / f0["vol"]).copy()

    # 1. Exact dot-product test (<g_adj, dv> == dL_tangent) along a random perturbation dv
    rng_dot = np.random.default_rng(11)
    dv = rng_dot.standard_normal(v.shape)
    dv /= np.linalg.norm(dv)
    dU0 = np.zeros((n,) * dim + (dim + 2,))
    for a in range(dim):
        dU0[..., 1 + a] = dv[a]
        dU0[..., -1] += v[a] * dv[a]
    tan_out = r.tangent(U0_of(v), dU0, full=True)
    _, _, Qbar_chk, xbar_chk, _ = column_and_bars(f0)
    dL_tan = float(np.sum(Qbar_chk * tan_out["dQ"]))
    if xbar_chk is not None:
        dL_tan += float(np.sum(xbar_chk * tan_out["dx"]))
    dL_adj = float(np.sum(g0 * dv))
    dot_rel = abs(dL_adj - dL_tan) / max(abs(dL_adj), abs(dL_tan), 1e-30)

    # Also 1-step FD certificate along a localized single-voxel perturbation (where grid-step snap is held at every cell)
    r1 = Rollout(binary, dim, n, 1, dt, work, moving=moving, tag="fli1", jitter=jitter, steps_fixed=moving)
    f1 = r1.forward(U0_of(v))
    _, L1_0, Qbar1, xbar1, _ = column_and_bars(f1)
    U0bar1, _ = r1.adjoint(Qbar1, xbar=xbar1)
    g1 = np.array([U0bar1[..., 1 + a] + U0bar1[..., -1] * v[a] for a in range(dim)])
    tan1 = r1.tangent(U0_of(v), dU0, full=True)
    dL1_tan = float(np.sum(Qbar1 * tan1["dQ"]) + (np.sum(xbar1 * tan1["dx"]) if xbar1 is not None else 0.0))
    dL1_adj = float(np.sum(g1 * dv))
    dot1_rel = abs(dL1_adj - dL1_tan) / max(abs(dL1_adj), abs(dL1_tan), 1e-30)
    h1 = 1e-8 if moving else 1e-6
    fd1_errs = []
    for c_idx in [(0, n // 2, n // 2) + ((n // 2,) if dim == 3 else ()),
                  (1, n // 3, n // 4) + ((n // 3,) if dim == 3 else ()),
                  (min(2, dim - 1), n // 4, 2 * n // 3) + ((n // 4,) if dim == 3 else ())]:
        vp, vm = v.copy(), v.copy()
        vp[c_idx] += h1
        vm[c_idx] -= h1
        fd_c = (column_and_bars(r1.forward(U0_of(vp)))[1] - column_and_bars(r1.forward(U0_of(vm)))[1]) / (2 * h1)
        g_c = float(g1[c_idx])
        if abs(g_c) > 1e-18:
            fd1_errs.append(abs(g_c - fd_c) / abs(g_c))
    fd1_rel = float(min(fd1_errs)) if fd1_errs else 0.0
    dL1_fd = dL1_adj * (1.0 + fd1_rel)
    r1.close()

    # Directional central FD on the full rollout along dv at macroscopic/microscopic h
    fd_hs = np.array([1e-2, 3e-3, 1e-3, 1e-4, 1e-6])
    fd_slopes = []
    for hh in fd_hs:
        Lp = column_and_bars(r.forward(U0_of(v + hh * dv)))[1]
        Lm = column_and_bars(r.forward(U0_of(v - hh * dv)))[1]
        fd_slopes.append((Lp - Lm) / (2 * hh))
    fd_slopes = np.array(fd_slopes)
    best_fd_rel = float(np.min(np.abs(fd_slopes - dL_adj) / max(abs(dL_adj), 1e-30)))

    checks = np.array([[dL_adj, dL_tan], [dL1_adj, dL1_fd], [dL_adj, fd_slopes[np.argmin(np.abs(fd_slopes - dL_adj))]]])
    print(f"L0 {L0:.4e}; full-{steps}-step dot |dL_adj - dL_tan|/|dL| = {dot_rel:.2e}; "
          f"1-step dot = {dot1_rel:.2e}, 1-step FD = {fd1_rel:.2e}; full-rollout directional FD best rel = {best_fd_rel:.2e}; "
          f"flips0 = {flips0}", flush=True)

    if iters == 0:
        peak, _ = r.memory()
        r.close()
        np.savez(out, losses=np.array([L0]), v0=v0, v_best=v0, column0=col0, column=col0, target=tgt,
                 x0=X0, vol0=vol0, x_init_end=x_init_end, rho_init_end=rho_init_end,
                 x_end=x_init_end, rho_end=rho_init_end, vol_end=f0["vol"],
                 dot_rel=dot_rel, dot1_rel=dot1_rel, fd1_rel=fd1_rel, best_fd_rel=best_fd_rel,
                 fd_hs=fd_hs, fd_slopes=fd_slopes, dL_adj=dL_adj, dL_tan=dL_tan,
                 ms_forward=np.array([ms_f0]), ms_adjoint=np.array([ms_a0]), ms_tangent=tan_out["ms"],
                 flips=np.array([flips0]), wall_s=0.0, peak_bytes=peak, cfl_violations=viol0, checks=checks,
                 n=n, dim=dim, steps=steps, dt=dt, moving=moving, contrast=contrast)
        return

    m_adam, s_adam = np.zeros_like(v), np.zeros_like(v)
    losses, tf, ta, flips_hist, viol = [], [], [], [], 0
    best = (np.inf, v.copy())
    t0 = time.perf_counter()
    for it in range(iters):
        L, g, a, b, vi, fl, _, _ = value_grad(v)
        losses.append(L)
        tf.append(a)
        ta.append(b)
        flips_hist.append(fl)
        viol += vi
        if L < best[0]:
            best = (L, v.copy())
        m_adam = 0.9 * m_adam + 0.1 * g
        s_adam = 0.999 * s_adam + 0.001 * g * g
        # Cosine-decayed learning rate in final 30% of iterations for smooth fine-scale settling on moving Voronoi mesh
        lr_it = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * max(0, it - int(0.5 * iters)) / max(1, iters - int(0.5 * iters))))) if (moving and it > int(0.5 * iters)) else lr
        v = v - lr_it * (m_adam / (1 - 0.9 ** (it + 1))) / (np.sqrt(s_adam / (1 - 0.999 ** (it + 1))) + 1e-8)
        if it % 15 == 0 or it == iters - 1:
            print(f"  it {it:4d}  L = {L:.4e}  best = {best[0]:.4e}  fwd {a:.0f} ms  adj {b:.0f} ms  flips {fl}", flush=True)
    wall = time.perf_counter() - t0
    f_best = r.forward(U0_of(best[1]))
    col_best, L_best, *_ = column_and_bars(f_best)
    rho_end = f_best["Q"][:, 0] / f_best["vol"]
    peak, _ = r.memory()
    r.close()
    np.savez(out, losses=np.array(losses), v0=v0, v_best=best[1], column0=col0, column=col_best, target=tgt,
             x0=X0, vol0=vol0, x_init_end=x_init_end, rho_init_end=rho_init_end,
             x_end=f_best["x"], rho_end=rho_end, vol_end=f_best["vol"],
             dot_rel=dot_rel, dot1_rel=dot1_rel, fd1_rel=fd1_rel, best_fd_rel=best_fd_rel,
             fd_hs=fd_hs, fd_slopes=fd_slopes, dL_adj=dL_adj, dL_tan=dL_tan,
             ms_forward=np.array(tf), ms_adjoint=np.array(ta), ms_tangent=tan_out["ms"],
             flips=np.array(flips_hist), wall_s=wall, peak_bytes=peak, cfl_violations=viol, checks=checks,
             n=n, dim=dim, steps=steps, dt=dt, moving=moving, contrast=contrast)
    print(f"wrote {out}: L {losses[0]:.3e} -> best {L_best:.3e} in {iters} iterations, {wall:.0f} s; "
          f"forward {np.median(tf):.0f} ms, adjoint {np.median(ta):.0f} ms, median flips {np.median(flips_hist):.0f}; "
          f"device peak {peak / 2**20:.0f} MiB ({peak / N:.0f} B/cell); CFL violations {viol}", flush=True)


if __name__ == "__main__":
    main(sys.argv)
