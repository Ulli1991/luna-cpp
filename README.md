# luna-cpp

Moving-mesh hydrodynamics on GPUs. luna-cpp solves the Euler equations with finite volumes on the exact Voronoi meshes of [voronoi-cpp](https://github.com/Ulli1991/voronoi-cpp), whose latest `main` the build fetches. The mesh can stay fixed, or move with the gas so that cells follow the flow. It is written in Kokkos C++ and runs on CUDA (tested on an A100 40 GB), with OpenMP and Serial builds of the same code for checks. Every result is measured against LUNA, a static-grid GPU code, as the yardstick.

One run from start to finish. Each step takes a time step, then advances the gas on a static mesh, or on a moving one with fluxes on the old and the new mesh. The green boxes are calls into voronoi-cpp.

BSD 3-Clause, see [LICENSE](LICENSE).

## Where it stands

- **Accuracy:** on shocks and contacts the moving mesh often beats LUNA at the same resolution, because cells follow the gas: sharper contacts on Sod, a smaller error on Shu-Osher and Woodward-Colella, and Sedov's low-density centre resolved down to 10⁻³ where fixed grids stop near 10⁻². On smooth flow the static mesh matches LUNA, and the moving mesh is second order in 3D, 2D and 1D.
- **Speed:** in 2D and 3D LUNA is faster per cell update than the Voronoi modes (in 3D 5.2 times per cell and 1.9 times per face, static `grad16` against LUNA FP64 at 256³), while the fixed-grid CUDA kernel runs at 2.66 G cell updates/s at 256³ and stays flat to 512³ (2.63 G cell updates/s); in 1D the two are level, and ours is faster below 4M cells. The moving mesh needs fewer steps (925 against LUNA's 4035 on Sedov at 256³), but not enough fewer to win on GPU time yet.
- **Scale:** 256³ cells fit on one 40 GB A100, moving or static.

## Install and build

```sh
git clone https://github.com/Ulli1991/luna-cpp.git
```

luna-cpp builds against the latest voronoi-cpp: the configure step fetches voronoi-cpp's current `main` from GitHub (CMake FetchContent, into `<build>/_deps/`), and a reconfigure fetches it again when `main` has moved. Two options change that:

- `-DLUNA_VORONOI_COMMIT=<sha>` builds exactly that commit, for runs that must be reproduced (papers, bit gates).
- `-DLUNA_VORONOI_SOURCE=<dir>` builds against a local voronoi-cpp checkout as it is, with uncommitted changes: for work on both repositories at once, and where there is no network. Raven's compute nodes have none, so there either configure on the login node or an `interactive` node and compile in Slurm, or give a local checkout. With `LUNA_VORONOI_COMMIT` as well, configure stops unless the checkout is at that commit.

Without network a reconfigure keeps the commit fetched before and warns. Every program and test prints the commits it was built with as its first line, `build: luna-cpp=<sha> luna_dirty=0 voronoi-cpp=<sha> voronoi_dirty=0 voronoi_origin=main|commit|local` (`dirty`: uncommitted changes in that tree), and so does `<build>/luna_build_info.txt`. The same goes into `hydro_sedov`'s snapshots (attributes `luna_cpp_commit`, `voronoi_cpp_commit`, their `_dirty` flags and `voronoi_cpp_origin` on `/cells`) and, as `<file>.build.json`, next to the `.npy` and `.bin` files of `hydro_1d`, `hydro_wave3d` and `hydro_kh2d`. Building against the fetched `main` was checked with voronoi-cpp 7da61fb (its `main` of 2026-11-23) against 1741a1a, the commit used before (jobs 32906593 and 32906612, one A100 at 1305 MHz): every bit hash is equal, moving 3D included (1D, 2D, static and moving Sedov, the 3D vortex); moving Sedov to 1e4 yr has the same field L1 to all printed digits and no stuck steps at 128³ and 256³; and the moving step is 5.4 % faster at 128³ and 1.8 % at 256³ (mesh part 6.00 to 5.01 ms and 36.9 to 34.4 ms, 2252 to 2155 B/cell). What a voronoi-cpp change may change, and what to rerun, is in [TESTING.md](TESTING.md#when-voronoi-cpp-changes).

Dependencies:

- CMake 3.16 or later and a C++17 compiler (gcc 14/15 tested).
- Kokkos 5.0 (5.0.2 in CI, 5.0.99 on Raven) with CUDA, OpenMP or Serial. CUDA uses `Kokkos_ARCH_AMPERE80` on an A100, Kokkos' `nvcc_wrapper`, and CUDA 13.0.
- HDF5 (C) for `hydro_sedov`; without it the other targets still build.

CUDA (A100), on Raven:

```sh
module load gcc/14 cuda/13.0 cmake hdf5-serial
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/u/uli/kokkos-cuda \
  -DCMAKE_CXX_COMPILER=/u/uli/kokkos-src/bin/nvcc_wrapper -DCMAKE_CXX_EXTENSIONS=OFF
cmake --build build-cuda -j4
```

OpenMP (CPU), on Raven:

```sh
module load gcc/15 cmake hdf5-serial/1.12.2
cmake -S . -B build-omp -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/u/uli/kokkos-gcc15 -DCMAKE_CXX_FLAGS=-march=icelake-server
cmake --build build-omp -j4
```

Elsewhere, point `CMAKE_PREFIX_PATH` at a Kokkos installation with the backend you want. On Raven, configure where there is network (login or `interactive` node; it fetches voronoi-cpp) or with `-DLUNA_VORONOI_SOURCE`, compile inside a Slurm job (at most `-j4` on the login node), and run GPU work through Slurm.

`cmake --build` with no target gives `hydro_sedov`, `hydro_1d`, `hydro_kh2d`, `hydro_wave3d` and the tests. voronoi-cpp (fetched at configure) is the mesh library only, so the solver lives here. The CMake targets keep the `luna_` prefix from the split: `luna_hydro_library`, `luna_hydro_sedov`, `luna_hydro_1d`, `luna_hydro_kh2d`, `luna_hydro_wave3d`; build one with `--target luna_hydro_1d`.

### Compiler flags in use

- Release: `-O3 -DNDEBUG` (CMake's default), C++17 required (Kokkos sets `-std=c++20`), warnings `-Wall -Wextra -Wpedantic` on the programs.
- CUDA: `nvcc_wrapper` with `-extended-lambda -arch=sm_80`. Kokkos forces `CMAKE_CXX_EXTENSIONS=OFF` for this install and warns unless it is given. Do not set it for the OpenMP build: there the code compiles with `-std=gnu++20`, and `-std=c++20` changes gcc's FP contraction, so the bits.
- OpenMP: `-fopenmp` from Kokkos. The project sets no `-march`; use `-DCMAKE_CXX_FLAGS=-march=icelake-server` on Raven's CPUs.
- `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON` (always on in `CMakeLists.txt`) writes the database clang-tidy needs: `bash scripts/lint_cpp.sh build-omp` (Raven: `module load clang/20`).
- `-DVORONOI_SANITIZERS=ON` adds address and undefined-behaviour sanitizers to a host build.
- `-DLUNA_DERIVATIVE_TESTS=ON` adds `hydro_derivatives_test` (off by default while the derivatives are new).
- `-DLUNA_DERIVATIVE_EXAMPLES=ON` builds the derivative examples `sod_theta` and `rollout` (`src/examples/`).
- `-DLUNA_BIT_EXACT=ON` turns off FMA contraction (`-fmad=false` on the device, `-ffp-contract=off` on the host). The fixed grid then gives LUNA's bits, and `grid_test` checks them bit for bit. Off by default, because contraction is faster; the grid then agrees with LUNA to rounding.

## Running

```text
hydro_sedov <side> <jittered|uniform> [--moving] [--order=0|1] [--riemann=hllc|hll] [--limiter=face|none]
            [--precision=default|double|grad32|grad16|single|mixed|low] [--bulk=km/s]
            [--out=dir] [--snapshots=10] [--steps=max] [--memory] [--update=face|cell] [--phases] [--keep-mesh]
            [--curve=hilbert|morton|moore|gray|row|rcm] [--every=k] [--plain-faces] ...
hydro_kh2d <N> [--moving] [--out-times=t,...] [--stop-after=<s>] [--resume] ...
hydro_1d <problem> <N> [--moving] [--limiter=face|none|minmod|vanleer] [--dt=luna|arepo|fixed] [--courant=c] ...
hydro_wave3d <sound|simple|vortex|tube> <nx> [--moving] [--precision=...]
hydro_sedov <side> grid --grid [--kernel=cuda|kokkos] [--limiter=minmod|mc|vanleer] [--riemann=hllc|hll] [--cfl=0.8]
            [--tile=x,y,z] [--split=1|0] [--specialise=1|0] [--bounded=1|0] [--boundary=outflow|periodic|reflective|diode] [--floors] [--first-order] [--in=U0.npy] [--length=L] [--gamma=g] [--t-end=t] [--steps=max] [--out=file.npy]
sbatch -o <logs>/hydro-%j.out scripts/hydro_a100.sh build-cuda <out> <mode>
```

`hydro_sedov` needs HDF5 and writes snapshots. Every program prints its `build:` line (the luna-cpp and voronoi-cpp commits) first on stdout.

## The method

- **Finite volumes on a Voronoi mesh.** `hydro::FiniteVolume<D>` (`src/hydro/finite_volume.hpp`) handles 3D and 2D from one template; 1D has its own fused kernel (`finite_volume_1d.hpp`).
- **Static mesh: MUSCL-Hancock.** Least-squares gradients of the primitive variables, limited at the face centroids as in AREPO; one flux pass per step, with each face's two states predicted half a step in time, through HLLC (default) or HLL along the face normal, with one global time step (AREPO next generation's face and cell terms, taken in one reduction).
- **Moving mesh.** Points follow the gas, with a small drift towards their cell centroids that keeps cells round. The mesh is repaired every step, and fluxes go through the moving faces. The moving step is a two-pass second-order Runge–Kutta (Heun) scheme with a MUSCL-Hancock-type predictor, after Pakmor et al. (2016, MNRAS 455, 1134): half the flux from the start-of-step states on the old mesh, then the mesh moves, then half the flux from states predicted a full step on the new mesh, with the gradients of the start of the step in both passes. That is the only moving step, in 1D, 2D and 3D. A single flux at the half step, an option until November 2026, is first order on a moving mesh and is gone. Points move by whole steps of the grid the mesh quantises them to, and the face velocities come from those moves, so rounding no longer makes a cell's volume change differ from what its faces swept ([#23](https://github.com/Ulli1991/luna-cpp/issues/23)).
- **Timing.** `hydro_sedov --phases` fences and times each phase of a step (the `phases_ms_median` and `throughput_M_per_s` lines); by default a step runs with no fences inside it and is timed whole (`step_wall_ms_median` and `G_cell_updates_per_s` in the `run` line; `gpu_s` sums those).
- **Precision.** 3D runs `grad16` by default: gradients and limiting in float with the gradient rows stored as FP16, everything else in double, except what the hydro only reads as offsets or step terms: on a moving mesh the face centroids are stored as float relative to the owner, and each point's move as int32 grid steps. Against `grad32` the moving step is 5.6 % (128³) and 5.8 % (256³) faster, with the field errors unchanged to three or four digits and a sound wave of amplitude 1e-6 kept (docs/measurements.md, "Precision levers of 2026-11-19"). 2D runs `grad32` (float gradients; the same errors as double on KH 2D and 6 to 12 % faster; an FP16 row of 8 values would pad to the same 32 B as a float row, so FP16 saves no bytes there and measured 0.4 to 0.6 % slower). 1D runs in double: its solver computes the gradients in registers inside one fused kernel and stores none, so there is nothing for a narrower type to save.
- **Bit-reproducible.** Every cell sums its faces in a fixed order, so an A100 run gives the same bits every time.
- **Derivatives (opt-in).** Hand-written tangents and adjoints of the step (`step_tangent`, `step_adjoint`, `step_moving_tangent`, `step_moving_adjoint` and the `*_tangent`, `*_adjoint` pieces in `euler.hpp`, `finite_volume.hpp` and `finite_volume_1d.hpp`): the static step in 1D, 2D and 3D, and the moving step at fixed mesh topology in 2D and 3D, whose mesh part is voronoi-cpp's geometry derivative (`voronoi::GeometryDerivative`, behind `hydro::GeometryDerivative` in `mesh_derivative.hpp`). `hydro_derivatives_test` (`-DLUNA_DERIVATIVE_TESTS=ON`) checks them against central differences and by the dot test; `--closeout` adds 20- and 100-step dot tests, the adjoint against finite differences, conservation and two corrupted adjoints that must fail. The examples (`-DLUNA_DERIVATIVE_EXAMPLES=ON`): `sod_theta`, the derivatives of a Sod tube's final state with respect to its six initial values, and `rollout`, a 2D or 3D rollout and its reverse-mode derivative for optimisers in Python. Notes: `research_notes/luna-cpp/research_notes/autodiff_*.md`.
- **Fixed grid (`hydro_sedov --grid`, in development).** LUNA's own fixed-grid step inside luna-cpp, with no mesh: `hydro::grid::GridFiniteVolume<D>` (`src/hydro/grid_finite_volume.hpp`). The numerics follow LUNA operation for operation (`grid.hpp`):
  - MUSCL-Hancock with LUNA's limiters (minmod, MC, van Leer);
  - per-axis HLLC and HLL cores (`HLLC::axis_core`, `HLL::axis_core` in `euler.hpp`);
  - LUNA's face rule and floors;
  - boundaries periodic, zero-gradient, reflective and diode, with two ghost cells;
  - LUNA's CFL time step.

  A predictor kernel and a faces kernel run the step; the faces kernel also leaves the next time step. `--split=0` runs the whole step in one kernel. Both come as a hand-written CUDA kernel (`grid_cuda.hpp`) and as a Kokkos kernel with the same numbering; the Kokkos kernel also runs on the CPU. Without FMA contraction (`-DLUNA_BIT_EXACT=ON`) a step gives LUNA's bits. The design and plan are in `research_notes/luna-cpp/research_notes/fixed_grid_2026-11-19.md`.

  **Speed against LUNA, like for like** (`scripts/grid_verify_a100.sh`; research note section 11):
  - **The comparison:** our bit-exact build (`-DLUNA_BIT_EXACT=ON`, FMA off, LUNA's bits, checked in the same runs at 128³) against LUNA's production Pallas step in FP64.
  - **The conditions:** the same A100 node, job and SM clock (1305 MHz); LUNA's own initial state; medians of three alternating rounds. ravg1002 (jobs 33199327–35, 33199880), with ravg1014 within 1–2 %.
  - **Ahead in every case measured:** Sedov with minmod or MC, a periodic MC sound wave, reflective boundaries, and floors on, at 256³ and 384³. That is 1.44–2.04x on the whole step and 1.43–1.66x on kernel time alone; for example Sedov minmod 1.87 against 1.09 G cell updates/s at 256³, and 1.70 against 1.14 at 384³.
  - **Floors** now have kernels of their own (`Fixed<L, B, 1>`, with launch bounds): 1.61x at 256³ and 1.44x at 384³ (jobs 33232860/61). Before, they ran the run-time kernels and were 0.87–0.96x.
  - **Reference rows only:** our FMA build is 0–3 % above the bit-exact build. LUNA in FP32 (another precision) reaches 1.9–2.7 G. The Kokkos kernels reach 0.73–0.78 G (not specialised).

  Not yet measured: first-order faces (they still run the run-time kernels); diode boundaries; sizes other than 256³ and 384³.

  The step is split as LUNA's: a predictor kernel stores each cell's half-step state, then a faces kernel in blocks of 128 threads computes the fluxes and the update. Every lever is in `docs/tried.md`.
- **Stuck mesh steps.** When the mesh's device repair leaves stuck entries, voronoi-cpp's default `Fallback::cheapest` clips the cells around them again on the device and stitches them in (local repair) up to n / 64 stuck entries, and rebuilds the mesh past that or when the local repair does not finish. Before abd3d39 a few stuck entries went to a host finish and more to a rebuild. `hydro_sedov` prints `stuck_steps`, `local_repairs`, `local_cells` and `rebuilds` in its `mesh_updates` line. Moving Sedov to 1e4 yr, two runs per commit: nothing stuck at 128³; at 256³ (919 steps) one run on abd3d39 had one step with 6 stuck entries, repaired locally (49 cells, no rebuild), and ended with the same bits as the runs that did not stick. Which step sticks follows the order of the device flips' atomics, so it changes from run to run.
- **Static meshes keep only what a step reads.** After its set-up the hydro holds the mesh arrays a static step reads (face sides, face geometry, cell lists, cell volumes and centroids, positions) and scratch of its own (`FiniteVolume::release_mesh`), and `hydro_sedov` destroys the mesh with its tetrahedra, circumcentres, repair state, rings and face numbering: 1107 B/cell during the steps in `grad16` (1199 in FP64; job 33201134), the same bits and speed; `--keep-mesh` keeps the whole mesh. The peak of the run is still the mesh build and set-up, 2034 B/cell.
- **Mesh memory layout** (voronoi-cpp's `voronoi::Layout`, [#34](https://github.com/Ulli1991/voronoi-cpp/issues/34)). In 3D the cells' face lists carry the owner bit, so the hydro reads a face's side from the list; a static mesh also numbers its faces by owner (+135 B/cell). A moving mesh does not, because renumbering every step costs the mesh more than it saves the hydro ([#53](https://github.com/Ulli1991/voronoi-cpp/issues/53)). Same bits as without; `--plain-faces` turns both off. `--every=k` re-sorts the cells along `--curve` every k steps; the hydro carries its cell arrays across (`FiniteVolume::follow_resort`), and the run's bits change with the order. Re-sorting is off unless asked for (`FiniteVolume::no_resort`), although voronoi-cpp's own default is every 25 updates: in whole Sedov runs a re-sort makes the hydro 6 to 8 % faster but itself costs about one step, and at 256³ moving it runs out of memory (research note `moving_structure_2026-11-18.md`, branch `moving-structure`).

## Results in 1D

All 1D figures are density at the final time, at the resolution named, with zooms on the hard regions. Lines: moving mesh, static mesh, LUNA (MC limiter) and the exact or high-resolution reference.

### Sod shock tube

The standard Riemann problem: a rarefaction, a contact and a shock, N = 512. The moving mesh has the sharpest contact, and 2.5 times LUNA's error at the tail of the rarefaction (x = 0.48). Static lies on LUNA.

### Shu-Osher

A Mach 3 shock running into a sine wave in density, which it compresses into short waves behind it, N = 1024 on LUNA's domain. Moving keeps the left wall at the fixed inflow state and adds cells there as gas enters, 1508 at the end; static and LUNA use a zero-flux wall. Moving resolves the short waves at least as well as LUNA.

### Woodward-Colella

Two blast waves between reflecting walls that collide, N = 2048. Moving holds the contacts and shocks in far fewer cells than LUNA, with one overshoot at x = 0.765.

### Convergence

The error of the reconstructed field against resolution on the three tests. Moving is ahead of LUNA in density on Sod (2 to 13 % behind in pressure), at or below LUNA on Shu-Osher up to 2¹⁷ cells, and ahead on Woodward-Colella, where its density error stalls near 3.4e-4.

### Cost to reach an error

GPU seconds needed to reach a given error. LUNA wins Sod and Shu-Osher, by 7 to 16 times on Shu-Osher, where the moving mesh takes 7.5 times the steps and ends with 1.47 times the cells. Woodward-Colella is close, and only the moving mesh reaches a density error of 1e-3 in the ladder.

### Titarev-Toro

A shock running into a high-frequency entropy wave, whose short waves are hard to keep behind the shock. Moving, static and LUNA all follow the high-resolution LUNA and AthenaK references through the waves and at the shock.

### Toro test 5

Two shocks with a strong contact between them that barely moves. The moving mesh holds the contact in about two cells, where LUNA and static smear it over about ten.

### Toro test 2: near vacuum

Two rarefactions running apart leave gas close to vacuum in the middle. All three follow the exact fans; the moving mesh, run on a wide line because its walls cannot yet let gas leave ([#14](https://github.com/Ulli1991/luna-cpp/issues/14)), has few cells left in the near-vacuum middle and misses its depth by a similar amount as the others.

### LeBlanc

An extreme shock tube, with a pressure ratio of 10⁹ across the start. Moving, static and LUNA are close to each other everywhere, and all three put the final shock slightly ahead of the exact one, a known difficulty of this test.

### Noh

Gas streaming into a wall builds a shock that moves back out, with a well-known dip in density at the wall, N = 1024. The moving mesh avoids most of the dip. It runs at its default time step since the wall entered AREPO's rule as the end cell's mirror ([#27](https://github.com/Ulli1991/luna-cpp/issues/27)); before, cold gas into the wall allowed one step of the whole run. Behind the shock it keeps a cell-to-cell density pattern of about 3e-4 of the density at every N, which nothing in the cells' frame damps, so its error stops falling near 2.5e-4 (N = 32768 on): level with LUNA at 512, twice LUNA's at 4096, 20 times at 131072.

### Sound wave

A small sound wave travelling once across a periodic line, the cleanest test of order on smooth flow. Static, LUNA and the moving mesh are second order. The moving mesh's error is smooth, about twice static's where the limiter clips the crest and the trough, and falls with N to 2e-8 of the amplitude at N = 65536; at 131072 it turns up to 1.4e-7, the rounding floor, as LUNA's does (6e-8; static 2e-8). Until November 2026 the moving error was noise from cell to cell that grew with N: the face velocities came from the point velocities while the volumes came from the rounded positions, and the two disagreed by rounding at every step ([#23](https://github.com/Ulli1991/luna-cpp/issues/23)). The faces now move exactly as the grid points do.

### Super-hard tube

Our own test that puts the hard parts of the other 1D tests on one line: a quiet region, smooth waves, a standing and a moving density peak, a sonic-point rarefaction, a jump with a pressure ratio of 10⁹, a slow shock, colliding streams, a near-vacuum gap and a double blast against a reflecting wall, with an open wall on the left. At t = 0.1 the stages have not met yet and most have an exact solution; by t = 2 the blast's reflections have swept through all of them. Shown are LUNA, static and moving at N = 4096 against the exact solution and LUNA's own run at 2²⁰ cells. Our static mesh matches LUNA in every stage; the moving mesh is ahead in every stage at t = 0.1 except the smooth waves (2.7 % behind) and the sonic rarefaction (level), and holds the peaks and the front of the blast in far fewer cells at t = 2. The moving mesh reaches t = 2 since a point whose cell is lopsided, its generator beyond 0.75 r of the centroid, moves with the gas velocity at the generator ([#25](https://github.com/Ulli1991/luna-cpp/issues/25)): at N = 4096 its density error over all stages is 1.15 against static's 2.66. The setup is in research_notes/luna-cpp/research_notes/super_tube_2026-11-10.md, the problem is `super-tube` in `problems_1d.hpp`.

**Against AREPO and GIZMO.** The same tube in AREPO (master e6227faf, moving Voronoi mesh) and GIZMO (`gpu_kokkos_unified` 7fe8985, MFM and MFV), from the same cell averages, at t = 0.1. The plot shows the L1 error per stage against the exact solution (stages A to G) or LUNA at 2²⁰ cells (S, H).

| code, L1 of ρ / v / P over all stages | N = 4096 | N = 32768 |
|---|---|---|
| LUNA = luna-cpp static | 1.02 / 1.53 / 10.0 | 0.231 / 0.305 / 2.12 |
| luna-cpp moving | 0.386 / 0.955 / 6.71 | 0.0571 / 0.151 / 0.916 |
| AREPO | 0.644 / 1.69 / 11.5 | 0.111 / 0.322 / 1.61 |
| GIZMO MFM | 1.10 / 2.51 / 20.0 | 0.168 / 0.548 / 2.72 |
| GIZMO MFV | 0.894 / 1.71 / 18.0 | 0.134 / 0.315 / 2.51 |

The Riemann solver (AREPO uses its exact solver: with HLLC it stops in the first step), limiters, time integrators and mesh regularisation are each code's own. The walls are matched by a mirror image of the tube. Details and the final states are in luna-reference-solutions (`arepo/super_tube/`, `gizmo/super_tube/`). Neither code reached t = 2: AREPO stops with a NaN velocity at t = 0.53 (N = 4096), and GIZMO MFM's time step falls to 6·10⁻⁸ at t ≈ 0.91, both in stage E's swept-up thin gas.

Version 2 (`super-tube-v2`, research_notes/luna-cpp/research_notes/super_tube_v2_2026-11-18.md) keeps these stages and adds five of the hardest known 1D problems, to t = 4 on [0, 40.25]:
- cold gas at Mach 10⁴ leaving through the open wall;
- a jump with a density ratio of 10⁶ and a pressure ratio of 10¹²;
- Shu-Osher;
- Noh's cold colliding streams;
- a true vacuum.

The whole v2 tube at N = 4096: LUNA (floors on), static and moving against the exact solution (t = 0.1) and LUNA's run at 2²⁰ cells, with zooms below. Moving is the tube without the Mach 10⁴ stream, drawn where the two are the same. At t = 4 it stalled at t = 0.81 (#30). Below, the same at N = 32768, where it stalled at t = 0.65 (#30).

At t = 0.1 the moving mesh is level with static or ahead in every stage except the Mach 10⁴ stream. It cannot run that stream at all: cells cannot leave through the wall ([#14](https://github.com/Ulli1991/luna-cpp/issues/14)), and the resulting NaN state is reported as reaching the end ([#29](https://github.com/Ulli1991/luna-cpp/issues/29)). Without that stream it stalls at t = 0.81 (N = 4096) and t = 0.65 (N = 32768), when the 10⁻⁶ slab, squeezed between two shocks, takes all its points into a layer about 10⁻⁶ wide ([#30](https://github.com/Ulli1991/luna-cpp/issues/30)). LUNA reaches t = 4 with its positivity floors on (`preserve_face_states`, off by default). Without them its pressure goes negative in the Noh stage after t ≈ 0.32 at N = 4096 and 32768. LUNA at 2²⁰ serves as the reference, and our static mesh at 2¹⁹ lies within 3.5·10⁻² of it in every stage.

Density in three of the new stages at t = 0.1 (top) and t = 4 (bottom), at N = 4096 (left) and 32768 (right): the 10⁶ density jump, Noh's colliding streams and the true vacuum. The other stages are in `docs/figures/super_tube_v2_*.png`.

### Stage L alone

The tube v2's 10⁶ density jump on its own, with density ratios of 10³, 10⁶ and 10⁹: one Riemann problem on a line wide enough that no wave reaches its open walls, so it has an exact solution up to t = 4 (`stage-l-3`, `-6`, `-9` in `problems_1d.hpp`). Shown is the density error against the exact solution at t = 0.1 and 4, for N = 1024 to 32768. LUNA with its floors on and our static mesh agree to the digits shown, and all converge at first order. The moving mesh reaches t = 4 at 10³ and 10⁶, and is 1.2 to 1.7 times better than static at 10⁶. At 10⁹ it stops: at N = 1024 the near-vacuum gas at the open wall blows up by t = 0.015, and from 2048 on that gas reaches the wall at t ≈ 3.7 ([#14](https://github.com/Ulli1991/luna-cpp/issues/14)). On its own the stage does not pile up its points. The tube's stall ([#30](https://github.com/Ulli1991/luna-cpp/issues/30)) needs the 10⁻⁶ slab squeezed between two shocks, which a reduced case holds (CTest `hydro1d_issue30`, disabled until #30 is fixed). Setup, data and the diagnosis are in research_notes/luna-cpp/research_notes/stage_l_2026-11-19.md.

### All 30 tests against resolution

The density error against the number of cells for every 1D test, with the order at the bottom of each panel (S static, L LUNA, M moving, W moving on a wide line). Static and LUNA agree everywhere. The moving mesh is ahead on most shock tests, often by an order of magnitude, behind on Noh, and second order on the sound waves; on the entropy wave, which the moving points carry exactly, it stays at rounding, below 1e-7.

## Results in 2D

### Kelvin-Helmholtz instability

Two shearing layers whose interface rolls up into billows (McNally, Lyra & Passy 2012), at t = 0, 1, 2.5, 4 and 5, moving mesh against LUNA, both N = 2048. They agree up to the first roll-up. Past t = 2.5 secondary instabilities set in earlier on the moving billows; neither run is converged there.

### The moving mesh inside a billow

The moving mesh at t = 4 (N = 512): the whole box and three nested zooms into one billow, with the exact Voronoi cells drawn over the density. Cells stretch and gather along the rolled-up layers.

### Density against LUNA

Density at t = 1.0, 1.5, 2.5 and 3.0 for LUNA, static and moving (N = 2048), with the differences from LUNA. Static stays close to LUNA throughout (mean difference 4e-8 at t = 1 to 6e-4 at t = 3). The moving billows stop matching after t = 1.5 (0.012 at t = 2.5).

### Growth of the instability

The error of the instability's growth against the published reference curve, for N² cells. LUNA and static lead at the same N, and LUNA in GPU time. Moving with a single flux at the half step (removed) stalled near 4e-4; the moving step on both meshes recovers.

## Results in 3D

### Yee vortex

A smooth isentropic vortex carried for ten time units, the standard test of order on smooth flow. With a single flux at the half step (removed) the moving mesh was first order; on both meshes (2-pass RK2) and with the 1-pass ALE step (`grad16`, avg $L_1(\rho)$ 2.98e-3 → 4.42e-4 → 9.73e-5 → 3.40e-5) it reaches order 2.2, then 1.5, close to static.

### Sedov blast

A point explosion (1e51 erg, n = 1 cm⁻³, 50 pc box, 1e4 yr). It tests shock capturing and the moving mesh's response to strong expansion, but cannot rank schemes: every code converges below first order (0.66 LUNA, 0.78 moving). Left, density in shells at 128³; right, error against resolution. These moving runs used a single flux at the half step, removed since.

### Sedov at 256³ against LUNA

Shock radius, density profiles at five times and the column density, against LUNA and the Sedov-Taylor solution. The two codes agree to 0.2 % on average, with up to 9 % of the peak at the shock. Both peaks sit below Sedov-Taylor because 256³ is coarse.

### Radial profiles

Density, velocity, pressure and temperature at 1e4 yr. The moving mesh follows Sedov-Taylor down to a density of 10⁻³ in the evacuated centre, where both fixed grids level off near 10⁻².

### The mesh at the shell

A slice through the 3D mesh at 1e4 yr. The moving cells gather in the shell and open up behind it; the static mesh stays uniform.

## Speed

Every mode on one A100 40 GB (SM clock 1305 MHz), Sedov 3D, 40 steps, the median step; luna-cpp main `b9072c5` on voronoi-cpp `e750bd0` and LUNA `920df2b`, every speed in one job (33661851, 2026-12-09; LUNA 384³ and 512³ plus minmod in job 33664643). The Voronoi modes in FP64 (`--precision=double`) and in their default `grad16` (double, with float gradients stored as FP16); the fixed grid in FP64 (also flat at 384³: 2.59 G cell updates/s, 9.10 GB; and 512³: 2.63 G cell updates/s, 21.5 GB). LUNA (MC and minmod, HLLC, its Pallas kernel, FP64; the median of its 10-step windows after the first, which holds the compile) reaches 1.50 / 1.57 G cell updates/s (MC) and 1.83 / 1.89 G cell updates/s (minmod) at 384³ / 512³ (6.80 / 16.1 GB). G cell updates per second, a cell update being one whole step of one cell. Peak memory in GB of 10⁹ bytes: ours from `--memory` (the peak of all arrays the code allocates during the steps), LUNA's what JAX reports in use (printed in GiB, converted). Data: [docs/data/scan_1gpu_33661851.csv](docs/data/scan_1gpu_33661851.csv).

| G cell updates/s | 32³ | 64³ | 128³ | 192³ | 256³ |
|---|---|---|---|---|---|
| fixed grid, FP64 | 0.615 | 1.68 | 2.40 | 2.62 | 2.66 |
| static Voronoi mesh, FP64 | 0.121 | 0.166 | 0.183 | 0.182 | 0.186 |
| static Voronoi mesh, `grad16` (default) | 0.164 | 0.234 | 0.264 | 0.266 | 0.271 |
| moving Voronoi mesh, 2-pass, FP64 | 0.0245 | 0.0634 | 0.0842 | 0.0862 | 0.0884 |
| moving Voronoi mesh, 2-pass, `grad16` (default) | 0.0258 | 0.0772 | 0.109 | 0.113 | 0.116 |
| moving Voronoi mesh, 1-pass ALE, `grad16` | 0.0241 | 0.0797 | 0.120 | 0.126 | 0.129 |
| LUNA, FP64 | 0.051 | 0.328 | 1.04 | 1.34 | 1.40 |
| **peak GB**, fixed grid | 0.006 | 0.043 | 0.34 | 1.14 | 2.70 |
| **peak GB**, static, FP64 / `grad16` | 0.039 / 0.036 | 0.31 / 0.29 | 2.51 / 2.32 | 8.49 / 7.83 | 20.1 / 18.6 |
| **peak GB**, moving 2-pass, FP64 / `grad16` | 0.064 / 0.061 | 0.51 / 0.49 | 4.08 / 3.89 | 13.8 / 13.1 | 32.6 / 31.1 |
| **peak GB**, moving 1-pass ALE, `grad16` | 0.064 | 0.51 | 4.06 | 13.7 | 32.5 |
| **peak GB**, LUNA | | 0.04 | 0.32 | 0.85 | 2.02 |

Per cell that is 1944 B moving (2-pass) and 1199 B static in FP64, 1852 B (2-pass) / 1938 B (1-pass ALE) moving and 1107 B static in `grad16`, the same at every size from 128³; fixed grid 161 B/cell (2.63 G cell updates/s and 21.5 GB at 512³); LUNA 120 B at 256³. All luna-cpp modes are flat from 128³ up; LUNA saturates from 192³. The fixed grid's row and LUNA's row are not like for like: ours is the default build (FMA contraction) with minmod, LUNA's runs MC, and the two are timed differently. Like for like, the fixed grid runs 1.72 times LUNA with minmod and 1.73 times with MC at 256³; see the fixed-grid section above. Per face the Voronoi gap is smaller: a LUNA cell has 3 faces of its own, ours 7.95, so the static hydro runs 1.48 G face fluxes/s at 256³ in FP64 (2.16 in `grad16`) against LUNA's 4.20 G, 35 % (51 %) of its rate. Moving Sedov 128³ takes 8.23 GPU seconds to 1e4 yr in `grad16` (349 steps, job 32906612 on voronoi-cpp 7da61fb; 8.68 on 1741a1a, job 32575043).

### Against resolution

The table above as a plot: FP64 solid, the default `grad16` dashed, 1-pass ALE dash-dot; peak memory below, the A100's 40 GiB dotted. Below 64³ the fixed cost per step dominates. Drawn by `scripts/make_figures.py throughput_scaling`.

### Precision options

Each precision option of the static and the moving step against size, in the same job as the table above, with LUNA FP64 for scale. Against double (FP64):

| gain against double | 32³ | 64³ | 128³ | 192³ | 256³ |
|---|---|---|---|---|---|
| static, `grad32` | +25 % | +34 % | +38 % | +39 % | +39 % |
| static, `grad16` (default) | +36 % | +41 % | +45 % | +46 % | +46 % |
| static, `single` | +33 % | +56 % | +59 % | +59 % | +59 % |
| moving, `grad32` | +3 % | +18 % | +23 % | +24 % | +25 % |
| moving, `grad16` (default) | +6 % | +22 % | +30 % | +31 % | +31 % |
| moving, `single` | +6 % | +30 % | +40 % | +42 % | +43 % |
| moving, 1-pass ALE, `grad16` | -2 % | +26 % | +42 % | +46 % | +46 % |

None of ours is FP32 throughout. `grad32` leaves the error against exact solutions unchanged to four digits on every test checked, and so does `grad16` (92 B/cell less than double moving, 92 B/cell static). `single` (float gradients, fluxes and Riemann solve, double geometry) is about 10 % faster than `grad16` with the same Sedov, vortex and 1e-3 sound-wave errors, but a sound wave of amplitude 1e-6 is lost in its rounding; it stays an option (docs/measurements.md).

### 1D, 2D and 3D

The same blast in each dimension. At the largest size the static hydro runs 2.66, 0.67 and 0.15 G cell updates/s against LUNA's 2.96, 1.46 and 0.95: level in 1D, LUNA 2.2 times ahead in 2D and 6.4 times in 3D, roughly in line with the number of faces per cell. Our 1D is faster than LUNA up to 4M cells.

## Tests

Run times are in [TESTING.md](TESTING.md). The mesh's own tests are in voronoi-cpp.

| Test | Specifies |
|---|---|
| `hydro` | HLLC and HLL fluxes, conservation, bit-identical runs, moving-mesh invariances (bulk velocity, Galilean blast) |
| `hydro_wave` | moving 3D step on smooth flow: Yee's vortex and a sound wave against measured bounds |
| `hydro2d` | 2D hydro, static and moving: uniform states, conservation, sound-wave order, Sod, Noh, a Galilean blast |
| `hydro1d_cases` | every 1D test of LUNA's suite plus two it lacks, 30 in all, against LUNA and the exact solutions, static and moving |
| `hydro1d` | 1D hydro: conservation, inflow, cells from a wall with the budget through it, Sod against the exact solution; LUNA's final states of Sod, Shu-Osher and Woodward-Colella at N = 16 to 1e-12 |
| `grid` | the fixed grid: LUNA's per-axis HLLC and HLL cores against `flux()`, uniform states on every boundary, conservation, the CUDA kernel against the Kokkos kernel bit for bit, and LUNA's own steps (25 cases in `src/test/data/luna_grid`, from `scripts/luna_grid_bits.py` on an A100) bit for bit without FMA contraction, to 1e-12 with it |
| `hydro_derivatives` (opt-in) | the hand-written tangents and adjoints (primitive, half step, HLL, HLLC, the limited gradient, whole static steps in 1D, 2D and 3D, the moving step in 2D and 3D): tangent against central differences away from switches, adjoint against tangent by the dot test; `--closeout` adds 20- and 100-step dot tests, the adjoint against finite differences, conservation and two corrupted adjoints |

```sh
ctest --test-dir build-cuda --output-on-failure
OMP_NUM_THREADS=1 ctest --test-dir build-omp
```

CI (`.github/workflows/checks.yml`) runs clang-tidy (ordinary build) and the CPU tests (ordinary and sanitizer builds) against a pinned Serial Kokkos 5.0.2 and voronoi-cpp's current `main`, on every push and pull request and daily, so a voronoi-cpp change that breaks luna-cpp shows within a day; the log names the commits built with. It does not run GPU jobs.

## Limitations

- **Speed.** The moving hydro takes 7.1 ns per cell at 128³ (`grad16`, job 33201134), 2.3 times its target of 3.1 ns (faster than the mesh, and LUNA's FP64 rate per face). Today's data flow, with face rows and fluxes stored and read back, has a floor of about 3900 B/cell, 3.1 ns at 80 % of the A100's bandwidth, so the target needs fewer bytes, not only better kernels; the flux kernels use no local memory since 2026-11-18 (HLLC took its upwind state by a reference to one of two arrays, which put both in local memory); the gradient sweep uses none either and is latency-bound at a quarter of the warps active (114 registers); its list walk loads the next entry ahead, 4 % off the sweep phase. Fewer bytes alone do not help at that occupancy: a fused flux and update (2026-11-19, the same bits, since removed) cut those passes' DRAM traffic by 36 % and made the moving step 14 % slower at 128³ and 256³, because the update then ran at the flux code's quarter of the warps ([research_notes/luna-cpp/research_notes/fused_step_2026-11-19.md](https://github.com/Ulli1991/research_notes/blob/main/luna-cpp/research_notes/fused_step_2026-11-19.md)). Every hydro change measured since 2026-11-18 has a row in [docs/tried.md](docs/tried.md).
- **1D moving mesh:** Woodward-Colella stalls near N = 2¹⁵; nothing removes points where gas leaves through an open wall.
- **2D and 3D moving mesh on smooth flow:** on a jittered mesh, which the regularisation relaxes, the density carries an error that does not fall with N: about 3e-8 in 2D (jitter 0.4) and 1.5e-6 in 3D (jitter 0.25), the same with or without the grid fix, so not rounding; its cause is open. It is invisible at the usual amplitudes and decides the error of a 1e-3 sound wave in 3D from nx = 96. On a lattice the moving mesh equals static.
- **Boxes:** periodic only in 3D and 2D; only 1D has walls.
- **Memory:** a moving 256³ run needs 36.2 of the 42.4 GB of a 40 GB A100 during its steps (2155 B/cell; 37.7 GB, 2247 B/cell in FP64); a re-sort (`--every`) does not fit beside it; a static run peaks at 2034 B/cell while the mesh is built and the hydro set up, though its steps need 1107; `--precision=mixed` does not fit a moving 256³ run on a 40 GB A100; a forced rebuild beside a moving 256³ run runs out of memory ([#11](https://github.com/Ulli1991/luna-cpp/issues/11)).
- **Bits:** CPU builds can differ from the GPU in the last bits for some modes; A100 runs are identical run to run.
- **Open bugs:** stuck flips at 256³ ([#8](https://github.com/Ulli1991/luna-cpp/issues/8): still seen, now handled. Moving Sedov 256³ to 1e4 yr sticks now and then: in one of four runs here, one step with 6 stuck entries. Since abd3d39 voronoi-cpp repairs such a step locally on the device, and that run ended with the same bits as the others. Why the repair sticks is not investigated.); NaN from zero-area faces on an exact lattice ([#6](https://github.com/Ulli1991/luna-cpp/issues/6)). Mesh bugs are listed in the [voronoi-cpp README](https://github.com/Ulli1991/voronoi-cpp#limitations-and-open-items).

## Roadmap

Done: 3D, 2D and 1D hydro on the exact mesh, one moving step (two-pass RK2 on the old and the new mesh) in every dimension, a first round of speed work, `grad16` and the moving-mesh precision levers in 3D.

1. One `main` and one general runner for 1D, 2D and 3D, reading a LUNA-style parameter file ([#18](https://github.com/Ulli1991/luna-cpp/issues/18)).
2. Hydro speed: the moving hydro below 3.1 ns per cell: fluxes summed where they are computed instead of stored, and a gradient sweep that hides its load latency.
3. A standing 3D test suite against LUNA ([#7](https://github.com/Ulli1991/luna-cpp/issues/7)).
4. Time integration study: RK2 with gradients recomputed on the new mesh against today's predicted states, and how the mesh should move within a step ([#1](https://github.com/Ulli1991/luna-cpp/issues/1)).
5. Local time steps ([#9](https://github.com/Ulli1991/luna-cpp/issues/9)), multi-GPU, refinement, self-gravity, and autodiff ([#12](https://github.com/Ulli1991/luna-cpp/issues/12)).

More ideas, each with a first test: [docs/ideas.md](docs/ideas.md).

## Repository layout

- `src/hydro/`: the solver, header-only: `precision.hpp`, `euler.hpp` (gas and fluxes), `finite_volume.hpp` (2D and 3D), `finite_volume_1d.hpp`, the fixed grid (`grid.hpp`, `grid_finite_volume.hpp`, `grid_cuda.hpp`), and the initial conditions and snapshots.
- `src/bench/`: the programs `hydro_sedov`, `hydro_1d`, `hydro_wave3d`, `hydro_kh2d`.
- `src/test/`: the tests.
- `cmake/voronoi.cmake`: where voronoi-cpp comes from (fetched `main`, a commit, or a local checkout); `cmake/build_info.cmake`: the commits each build records.
- `scripts/`: run scripts for the A100, figure scripts (`make_figures.py`, LUNA's `figstyle.py`), lint.
- `docs/`: figures, `design.md`, `measurements.md`, `ideas.md`.
- `code_paper_figs/`: figures for the moving-mesh & automatic-differentiation companion paper (`scripts/make_code_paper_figs.py`).

## Code paper figures

![Figure 1: Multi-code 1D shock-tube suite](code_paper_figs/fig1_multicode_shocks.png)

**Figure 1.** Classical 1D shock-tube benchmarks comparing `LUNA++` (moving and static Voronoi meshes) against `LUNA`, `AREPO`, kernel-equilibrated `GIZMO` MFM and MFV, `OpenGadget-3` (Wendland C4 SPH), and exact Riemann / `AthenaK` PPMX reference solutions across density $\rho$, velocity $v_x$, and pressure $P$: **(a)–(c)** Sod ($512$), **(d)–(f)** Shu–Osher ($1024$), and **(g)–(i)** Woodward–Colella interacting blast waves ($2048$).

![Figure 2: Titarev–Toro and LeBlanc moving-mesh benchmarks](code_paper_figs/fig2_titarev_toro_leblanc.png)

**Figure 2.** Extreme Lagrangian moving-mesh advantage in 1D across `LUNA++` (moving and static), `LUNA`, `AREPO`, kernel-equilibrated `GIZMO` MFM and MFV, `OpenGadget-3` (WC4 SPH), and exact / `AthenaK` PPMX references: **(a)** post-shock high-frequency entropy wave train in the Titarev–Toro test ($16384$ across all codes against `AthenaK` PPMX at $65536$); **(b)** Titarev–Toro $L_1(\rho)$ convergence across powers of two ($512$ to $16384$) for all codes; **(c)** full LeBlanc shock tube ($10^9$ thermal-energy ratio, $16384$ across all codes) and **(d)** zoom around the contact and shock front ($16384$ across all codes).

![Figure 3: Single-pass vs two-pass moving-mesh second-order convergence](code_paper_figs/fig3_moving_convergence_1pass_2pass.png)

**Figure 3.** Second-order $\mathcal{O}(N^{-2})$ moving-mesh convergence of `LUNA++` compared against `LUNA`, `AREPO`, `AREPO2`, `GIZMO` MFM and MFV, and `OpenGadget-3` (WC4 SPH): **(a)** 1D smooth nonlinear simple wave $L_1(\rho)$ from $256$ to $16384$ across all codes (`OpenGadget-3` with 16 neighbours and a neighbour-number tolerance of $10^{-5}$; `GIZMO` `gpu_kokkos_unified` `b5f45035`, whose MFV error here is first order in the time step); **(b)** 3D nonlinear Yee isentropic vortex $L_1(\rho)$ from $32^3$ to $256^3$ (`AREPO`, `AREPO2`, `GIZMO` MFM/MFV, and `OpenGadget-3` from $32^3$ to $128^3$), showing that the single-pass midpoint ALE scheme (`LUNA++` 1-pass ALE) matches two-pass Heun (`LUNA++` 2-pass Heun) at second order while naive single-flux evaluation degrades to first order.

![Figure 4: 2D Kelvin–Helmholtz instability roll-up and growth rate](code_paper_figs/fig4_kh_growth.png)

**Figure 4.** 2D moving-Voronoi Kelvin–Helmholtz instability (McNally et al. 2012): **(a)** density field at $t = 2.5$ ($2048^2$ `LUNA++` moving Voronoi cells); **(b)** zoomed billow at $t = 1.5$ ($1024^2$) preserving sharp Lagrangian contacts without secondary numerical billows; **(c)** Kelvin–Helmholtz mode-amplitude growth $M(t)$ across codes at $512^2$ (`LUNA++` moving and static, `LUNA`, `AREPO`, `AthenaK` PPMX, `GIZMO` MFM, `GIZMO` MFV) against the `Pencil` $4096^2$ reference.

![Figure 5: 3D Sedov–Taylor blast wave on a moving Voronoi mesh](code_paper_figs/fig5_sedov_3d.png)

**Figure 5.** 3D Sedov–Taylor point-explosion blast wave ($E_0 = 10^{51}\text{ erg}$, $n_0 = 1\text{ cm}^{-3}$, $256^3$ cells at $t = 10^4\text{ yr}$) in a single four-panel row: **(a)** exact $z = 25\text{ pc}$ planar cross-section of the 3D moving Voronoi mesh (`LUNA++` 1-pass ALE); **(b)–(d)** spherically binned radial number density $n(r)$, radial velocity $v_r(r)$, and pressure $P(r)$ comparing `LUNA++` 1-pass ALE, `LUNA++` 2-pass Heun, `LUNA++` static, `LUNA`, and the exact self-similar Sedov–Taylor solution.

![Figure 6: 1D, 2D, and 3D GPU aggregate cell updates, memory, and derivative scaling](code_paper_figs/fig6_roofline_scaling.png)

**Figure 6.** Single-GPU NVIDIA A100-SXM4-40GB aggregate cell updates (in Gcell updates/s) and memory scaling across power-of-two grids: **(a)** 1D ($256$ to $65536$) and **(b)** 2D ($256^2$ to $4096^2$) aggregate cell updates across `LUNA++` and `LUNA`; **(c)** 3D ($32^3$ to $512^3$) aggregate cell updates comparing fixed-grid CUDA (`2.66 Gcell updates/s` at $256^3$), `LUNA`, `LUNA++` static, `LUNA++` 1-pass ALE (`0.131 Gcell updates/s` at $256^3$), and `LUNA++` 2-pass Heun (`0.115 Gcell updates/s` at $256^3$); **(d)** 3D peak GPU memory footprint up to $512^3$; **(e)** 2D ($64^2$ to $2048^2$) and **(f)** 3D ($16^3$ to $64^3$) forward, tangent (JVP), and reverse-mode adjoint (VJP) aggregate cell updates on moving Voronoi meshes.

![Figure 7: Differentiable 2D moving-Voronoi Kelvin–Helmholtz twin seed inversion](code_paper_figs/fig7_autodiff_kh_twin.png)

**Figure 7.** Reverse-mode adjoint initial-condition inversion of 10 Fourier transverse-velocity seed modes through a deforming, flipping 2D Voronoi mesh ($T = 0.4$, $3300$ Delaunay flips per rollout, $\|g_{\rm adj} - g_{\rm tan}\|/\|g\| = 2.7 \times 10^{-14}$): **(a)** target evolved transverse velocity $v_y(x, y, T)$ on the deformed moving Voronoi mesh; **(b)** recovered initial mid-plane velocity perturbation $v_y(x, \frac{1}{2}, 0)$ comparing `LUNA++` moving and static inversions against truth $v_y^\star(x)$; **(c)** relative initial-condition error $\|v_y - v_y^\star\| / \|v_y^\star\|$ reaching $1.6 \times 10^{-7}$ across cold starts.

![Figure 8: 3D supersonic field-level inference on a moving Voronoi mesh](code_paper_figs/fig8_autodiff_field_inference.png)

**Figure 8.** 3D supersonic ($\mathcal{M} = 3.5$) field-level inference optimizing $3 \times N^3$ initial velocity controls through 230 moving-Voronoi steps and $1.4 \times 10^6$ ($32^3$) to $1.53 \times 10^7$ ($64^3$) 3D Delaunay flips per rollout via Revolve-checkpointed reverse-mode adjoints ($|\mathrm{d}L_{\rm adj} - \mathrm{d}L_{\rm tan}|/|\mathrm{d}L| = 1.7 \times 10^{-15}$): **(a)** unoptimized $\mathcal{M} = 3.5$ column density at $t_{\rm end}$; **(b)** target column density; **(c)** adjoint-optimized `LUNA++` moving-Voronoi column density overlaid with a mid-plane Voronoi mesh slice; **(d)** column-density MSE convergence across $32^3$ and $64^3$ `LUNA++` moving and static Voronoi meshes.
