"""LUNA's 3D step timed the way hydro_sedov --grid times luna-cpp's (research_notes/luna-cpp/research_notes/fixed_grid_2026-11-19.md).

Run with LUNA's environment on a GPU node (never the login node), outside LUNA's tree:
    PYTHONDONTWRITEBYTECODE=1 python luna_grid_time.py <N> <LIMITER> [problem=sedov|sound] [BOUNDARY=b] [floors=0|1] [x64=1|0]
        [steps=100] [warm=10] [out=<file.npy>] [ic_out=<file.npy>] [kernel=pallas]

problem sedov: LUNA's Sedov-Blast-3D with units (luna_grid_refs.sedov; BOUNDARY 1 unless given). sound: LUNA's Soundwave-3D (a
diagonal wave of amplitude 1e-6 at rest in the unit cube, gamma 5/3, BOUNDARY 0). floors=1: preserve_face_states (RAMSES floors,
smallr = smallc = 1e-10). x64=0: LUNA in FP32 (state and step in float32). The step is LUNA's production one
(setup.hydro.create_solver_distributed on one device: shard_map halo, Pallas divergence, U + dt dU). Each step: dt = LUNA's dt
function, then the step, then block_until_ready: the same timed region as hydro_sedov --grid (the whole step with its time step and
one host sync, no output). Prints the case (gamma, edge length, boundary), the initial state's Sedov values, the median step wall
time after `warm` steps; ic_out= writes the initial conserved state (float64 .npy, for hydro_sedov --grid --in=), out= the state
after `steps` steps.
"""
import os
import sys
import time
from dataclasses import replace

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from luna_grid_refs import sedov  # noqa: E402
from luna.template_config import Config  # noqa: E402
from luna.ic_generation.ic import initial_conditions  # noqa: E402
from luna.setup.hydro import create_solver_distributed, hydro_kernel_name  # noqa: E402
from luna.utils.grid_params import GridParams  # noqa: E402


def sound(n, limiter, kernel):
    """LUNA's Soundwave-3D in the unit cube, periodic, at LUNA's defaults."""
    cfg = replace(Config(), test_problem="Soundwave-3D", SPATIAL_DIMENSION=3, BOUNDARY=0, Nx=n, Ny=n, Nz=n, Lx=1.0, Ly=1.0, Lz=1.0,
                  ORDER=1, LIMITER=limiter, riemann_solver="hllc", CFL=0.8, t_end=1.0, enable_x64=True, PLOT_AFTER_SIM=False,
                  enable_checkpointing=False, hydro_kernel=kernel)
    return cfg, np.array(initial_conditions(cfg), dtype=np.float64)


def main():
    n, limiter = int(sys.argv[1]), int(sys.argv[2])
    extra = dict(a.split("=", 1) for a in sys.argv[3:])
    steps, warm, kernel = int(extra.get("steps", 100)), int(extra.get("warm", 10)), extra.get("kernel", "pallas")
    problem = extra.get("problem", "sedov")
    cfg, U0 = sedov(n, limiter, kernel) if problem == "sedov" else sound(n, limiter, kernel)
    if "BOUNDARY" in extra:
        cfg = replace(cfg, BOUNDARY=int(extra["BOUNDARY"]))
    if extra.get("floors", "0") == "1":
        cfg = replace(cfg, preserve_face_states=True)
    x64 = extra.get("x64", "1") == "1"
    if not x64:
        cfg = replace(cfg, enable_x64=False)
    cfg.validate()
    if "ic_out" in extra:
        ic_path = extra["ic_out"]
        if not os.path.exists(ic_path):
            tmp_ic = f"{ic_path}.tmp.{os.getpid()}"
            with open(tmp_ic, "wb") as f_ic:
                np.save(f_ic, U0)
            os.replace(tmp_ic, ic_path)
    if extra.get("ic_only", "0") == "1":
        return
    cuda_prof = extra.get("cuda_profile", "0") == "1"
    cudart = None
    if cuda_prof:
        import ctypes
        for lib in ("libcudart.so", "libcudart.so.12", "libcudart.so.13"):
            try:
                cudart = ctypes.CDLL(lib)
                break
            except OSError:
                pass
        if cudart is None:
            sys.exit("luna_grid_time.py: cuda_profile=1 requested, but libcudart.so could not be loaded")
    centre = n // 2
    print(f"luna_case: problem={problem} gamma={float(cfg.gamma)!r} L={float(cfg.Lx)!r} BOUNDARY={cfg.BOUNDARY} "
          f"floors={int(cfg.preserve_face_states)} x64={int(x64)}", flush=True)
    print(f"luna_ic: rho={float(U0[0, 0, 0, 0])!r} p_bg={float(U0[4, 0, 0, 0] * (cfg.gamma - 1.0))!r} E_bg={float(U0[4, 0, 0, 0])!r} "
          f"E_blast={float(U0[4, centre, centre, centre])!r}", flush=True)
    devs = np.asarray(jax.devices()[:1]).reshape(1, 1, 1)
    compute_dt, step, sharding = create_solver_distributed(cfg, GridParams.from_config(cfg), Mesh(devs, ("x", "y", "z")))
    U = jax.device_put(jnp.asarray(U0, dtype=jnp.float64 if x64 else jnp.float32), sharding)
    walls, dts = [], []
    prof_active = False
    profiled_steps = 0
    for s in range(steps):
        if cuda_prof and not prof_active and s >= warm:
            cudart.cudaDeviceSynchronize()
            cudart.cudaProfilerStart()
            prof_active = True
        t0 = time.perf_counter()
        dt = compute_dt(U)
        U = jax.block_until_ready(step(U, dt))
        walls.append(time.perf_counter() - t0)
        dts.append(float(dt))
        if prof_active:
            profiled_steps += 1
    if prof_active:
        cudart.cudaDeviceSynchronize()
        cudart.cudaProfilerStop()
    ms = 1e3 * float(np.median(walls[warm:]))
    cells = n ** 3
    print(f"luna_run: n={n} problem={problem} LIMITER={limiter} BOUNDARY={cfg.BOUNDARY} floors={int(cfg.preserve_face_states)} "
          f"x64={int(x64)} kernel={hydro_kernel_name(cfg)} steps={steps} warm={warm} profiled_steps={profiled_steps} step_wall_ms_median={ms:.4f} "
          f"G_cell_updates_per_s={cells / (ms * 1e-3) / 1e9:.4f} ns_per_cell={ms * 1e6 / cells:.4f} dt_first={dts[0]!r} dt_last={dts[-1]!r} "
          f"nan={int(np.isnan(np.asarray(U)).sum())}", flush=True)
    if "out" in extra:
        np.save(extra["out"], np.asarray(U, dtype=np.float64))


if __name__ == "__main__":
    main()
