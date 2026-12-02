"""The KH twin's loss along one line through the controls, on the moving mesh, with the moving step's switches logged per point.

L(p0 + t e) at t = +-10^-8 .. 10^-2 (log-spaced) and on a linear grid t in [-2e-3, 2e-3], e = the adjoint's gradient (with the
point velocities' derivative, dw) normalised; at each point, per step, the cells whose face list, regularisation regime (off, the
ramp, saturated) or quantised position differ from those at t = 0 (rollout `logmode`). The slopes the adjoints predict, with dw and
with the grid steps held, go beside it. Setup and controls as kh_twin.py (moving, jitter 0.15, dt 0.7 of the rule's).
    python kh_scan.py <rollout binary> <out.npz> <workdir> [--n=64] [--static]
"""
import os
import sys

import numpy as np

from rollout_client import Rollout
from kh_twin import GAMMA, P0, DV, T_G, fields, U0_of, p_bar, truth


def main(argv):
    binary, out, work = argv[1:4]
    opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in argv[4:])
    n, moving = int(opts.get("n", 64)), "static" not in opts
    jitter = 0.15 if moving else 0.0
    ps, T = truth(), 20 * T_G
    probe = Rollout(binary, 2, n, 1, 1e-6, work, moving=moving, tag="sprobe", jitter=jitter)
    X0, V0 = probe.geometry()
    vx, B = fields(X0)
    dt_rule = probe.cfl(U0_of(ps, vx, B))
    probe.close()
    dt_c = 0.4 / n / (np.sqrt(GAMMA * P0) + 0.5 * DV + 0.05)
    steps = int(np.ceil(T / min((0.7 if moving else 0.9) * dt_rule, dt_c)))
    dt = T / steps
    r = Rollout(binary, 2, n, steps, dt, work, moving=moving, tag="scan", jitter=jitter)
    held = Rollout(binary, 2, n, steps, dt, work, moving=moving, tag="scanh", jitter=jitter, steps_fixed=True)
    fin = r.forward(U0_of(ps, vx, B))
    u_obs = fin["Q"][:, 1:3] / fin["Q"][:, :1]

    def loss(Q):
        d = Q[:, 1:3] / Q[:, :1] - u_obs
        Qbar = np.zeros_like(Q)
        Qbar[:, 1:3] = V0[:, None] * d / Q[:, :1]
        Qbar[:, 0] = -V0 * np.sum(d * Q[:, 1:3], axis=1) / Q[:, 0] ** 2
        return 0.5 * np.sum(V0[:, None] * d ** 2), Qbar

    p0 = np.random.default_rng(0).normal(0, 0.01, 10)
    if moving:
        r.ask("logmode ref")
    L0, Qbar = loss(r.forward(U0_of(p0, vx, B))["Q"])
    g_dw = p_bar(r.adjoint(Qbar)[0], p0, B)
    _, Qbar_h = loss(held.forward(U0_of(p0, vx, B))["Q"])
    g_held = p_bar(held.adjoint(Qbar_h)[0], p0, B)
    held.close()
    e = g_dw / np.linalg.norm(g_dw)
    print(f"{'moving' if moving else 'static'} {n}^2, {steps} steps of {dt:.4e}; L0 {L0:.6e}; slope along e: dw {g_dw @ e:.6e}, "
          f"held {g_held @ e:.6e}", flush=True)
    if moving:
        r.ask("logmode cmp")
    t_log = np.logspace(-8, -2, 61)
    ts = np.concatenate([-t_log[::-1], t_log, np.linspace(-2e-3, 2e-3, 201)])
    Ls, tot, first = [], [], []
    cpath = os.path.join(work, "scan_counts.bin")
    for t in ts:
        Lt, _ = loss(r.forward(U0_of(p0 + t * e, vx, B))["Q"])
        Ls.append(Lt)
        if moving:
            r.ask(f"counts {cpath}")
            c = np.fromfile(cpath, dtype=np.int64).reshape(steps, 3)
            tot.append(c.sum(axis=0))
            first.append([int(np.argmax(c[:, k] > 0)) if c[:, k].any() else -1 for k in range(3)])
    Ls = np.array(Ls)
    for k in range(len(t_log)):
        if k % 6 == 0:
            i_p, i_m = len(t_log) + k, len(t_log) - 1 - k
            t = t_log[k]
            sl = (Ls[i_p] - Ls[i_m]) / (2 * t)
            sw = "" if not moving else (f"; switches at +t: faces {tot[i_p][0]} (first step {first[i_p][0]}), regime {tot[i_p][1]} "
                                        f"({first[i_p][1]}), position {tot[i_p][2]} ({first[i_p][2]})")
            print(f"  t {t:.1e}: central slope {sl: .6e} (dw {g_dw @ e: .3e}){sw}", flush=True)
    np.savez(out, t=ts, L=Ls, L0=L0, slope_dw=g_dw @ e, slope_held=g_held @ e, g_dw=g_dw, g_held=g_held, e=e, p0=p0,
             counts_total=np.array(tot) if moving else np.zeros((0, 3)), first_step=np.array(first) if moving else np.zeros((0, 3)),
             n=n, steps=steps, dt=dt, moving=moving)
    r.close()
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv)
