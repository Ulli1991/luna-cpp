# The moving step's structure towards 0.2 G cell updates/s, 2026-11-18

What structural change could take the whole moving step (voronoi-cpp mesh update plus luna-cpp hydro, averaged over a run)
from about 0.08 to the owner's 0.2-0.3 G cell updates/s (stretch 0.5) in double on one A100? Four candidates were
measured or costed:

1. re-sorting the mesh during the run;
2. running independent phases of a step concurrently;
3. mixed precision in the hydro's gathered data;
4. one flux pass per step instead of two.

No solver code was changed. Branch `moving-structure` from luna-cpp main `73f763a` (voronoi-cpp pin `abd3d39`). It adds
two things only:
- a whole-run mean line (`phases_ms_mean`) in `hydro_sedov`;
- the timing toy `src/bench/moving_overlap_toy.cpp`, which reaches `FiniteVolume`'s members by a scoped
  `#define private public`.

The pin bump is measured from a second tree, `/raven/u/uli/luna-cpp-moving-bump`: the same commit, with the submodule
checked out at voronoi-cpp main `1741a1a` (step-2x, re-sort on by default) and nothing else changed.

**Setup.** One A100-SXM4-40GB, application clock 1305 MHz (logged by every job). Sedov jittered, HLLC, `grad32`
(the 3D default), Courant 0.3, two passes, run to 1e4 yr.
- Rates are cell updates over the sum of the fenced phase times of the whole run (mesh included), not medians, so the
  cost of a re-sort is counted.
- Field L1 is `scripts/sedov_field_l1.py`.
- Jobs (logs in `/raven/u/uli/voronoi-cpp-joblogs/moving-structure/`): build 32528431; 128³, toy and KH 32529847;
  192³ 32530542 and 32530553/54 (two rounds); 256³ 32528671 and 32530543.

## Answer first

| option | measured or estimated effect on the whole step | memory | bits, accuracy | code, risk | verdict |
|---|---|---|---|---|---|
| Pin bump to voronoi-cpp `1741a1a` (step-2x), re-sort off | **measured**: mesh −9 to −10 % (128³ 10.35 → 9.44, 192³ 29.7 → 26.7, 256³ 66.7 → 59.9 ms); whole run +3.3 to +3.5 % (256³ 0.0818 → **0.0846** G) | +64 B/cell (`face_pyramid`) | Q bits change; Sedov L1 equal to all printed digits at 128³, 192³, 256³; KH 2D same hash | submodule only; luna-cpp compiles unchanged | take it, keeping `--every=0` (below) |
| Re-sort during the run (`every` = 25 or 100) | **measured**: the hydro gains 6 % (128³) to 8 % (192³), every kernel; but each re-sort costs about 11-22 ns/cell (46 ms at 128³, 75-84 ms at 192³), so the net is −2.5 % to +3.9 %; **256³ runs out of memory at the first re-sort** | +890 MiB transient (`order_keys`) on a 40.2 GB run | bits change; L1 equal to printed digits | none in luna-cpp; the re-sort's cost and memory are voronoi-cpp's | worth it only once a re-sort is cheap and fits; then about +5-8 % |
| Mesh update concurrent with the sweep and pass 1 (two streams) | **measured with a toy**: 0.23-0.30 ms saved of 14-19 ms (1-3 % of the step) | 24 B/cell (overlapping the repair only) to about 860 B/cell (the whole update; does not fit at 256³) | none | about 150 lines across both repos, a voronoi-cpp API split, event ordering | **drop**: the kernels fill the GPU on their own |
| Mixed precision that keeps the 1e-6 sound wave: FP16 gradients, float face centroids, float c and r, integer w | **estimated** 1.5-2 ms of 25.4 (6-8 %); two items measured before (+2-4 %, +1-2 %) | −40 to −130 B/cell | other last bits; the 1e-6 wave decides | one lever per commit, small | worth doing one by one, gated on the 1e-6 wave |
| Float stored fluxes (`single`) | measured before: `update` 4.3 → 2.0 ms, +10 % moving | −159 B/cell | **loses the 1e-6 sound wave** (L1/amp 1.25 against 3.7e-3) | exists as an option | not as a default |
| One flux pass per step | measured before: +26 % (63.5 → 80.0 M at 128³); about 5 ms of a step | −21 B/cell | **first order on smooth flow in 3D** (vortex rate 1, KH stalls at 4e-4); removed by the owner 2026-11-09 | the code is at `9480e7d` | revisit only as an accuracy test (below); a second-order single pass with mid-step geometry needs a second mesh update, which costs more than pass 2 |

**Can structure reach 0.2 G?** No: not on its own, and not with these four options together. The options that keep
accuracy add up to about +15-20 % on today's 0.08 G:
- pin bump +3.4 %;
- a cheap re-sort +5 %;
- the safe precision levers +6 %;
- hydro-speed-2's levers +2.5 %.

That gives about **0.095 G**. If a single flux pass proved second order in 3D (untested since #23's quantised face
velocity), about ×1.25 on top: **about 0.12 G**.

0.2 G at 128³ is 10.5 ms a step. That is the profile's speed of light for the step (about 9.7 ms, 2.7× under today):
every hydro and mesh kernel at its bytes. The step makes eight gathered passes over faces or lists: the sweep, the time
step's face pass, two flux passes, two updates, the mesh's `faces` and `cell_sums`, plus `screen` over the tetrahedra.
None of the structural options removes a pass while keeping the order, except a second-order single flux pass.

So 0.2 G needs both:
- **fewer gathered passes per step** (one flux pass, or no flux rows written and read back);
- **the mesh at its speed of light** (the repair's per-flip kernels, the ring walks, `faces`, `cell_sums`).

The second is kernel and algorithm work in voronoi-cpp, which the profile ranks at 2.6 ns/cell of the step's 12.4.

### Recommended order

1. **Bump the pin** to `1741a1a`, with `--every=0` kept explicit in luna-cpp: +3.4 %, measured. Before the bump:
   - `hydro_wave3d` and the 3D tests take `voronoi::Layout{}` through `FV::fast_layout`, so they would start
     re-sorting every 25 updates (other bits);
   - a 256³ moving run with re-sort on does not fit (below).
2. **Make the re-sort cheap and in place** (voronoi-cpp: no 890 MiB key array; luna-cpp `follow_resort` without
   allocations), then take every ≈ 100: +5-8 % on the hydro.
3. **Test, not build**: one flux pass at 3D with the quantised face velocity of #23. The code is at `9480e7d`; run the
   vortex ladder 64-256, the sound wave at jitter 0.25, and KH 2D. If it is second order, it is the only structural
   lever worth 20-25 %. If not (expected: the diagnosis blamed start-of-step geometry under non-rigid motion, not the
   face velocity), close it for good.
4. **Precision, one lever per commit**: integer w first (exact, no bits change), then float face centroids, FP16
   gradients, then float c and r. Each is gated on the 3D sound wave at amplitude 1e-6 and on GPU time to target
   error.
5. **Drop the stream overlap.** It is measured at 1-3 %.

## 1. Re-sort over whole runs

`hydro_sedov <side> jittered --moving --snapshots=1 --every=k`. Mean ms per step over the run, all phases fenced; G is
cell updates over the summed phase time. "hydro" = primitives + sweep phase + fluxes + update; "mesh" = drift +
`update()` (repair, re-sort, faces) + `update_cells()`.

| size, tree, every | steps | re-sorts | sweep | fluxes | update | hydro | mesh | step | **G cell updates/s** | field L1 rho, v_r, P |
|---|---|---|---|---|---|---|---|---|---|---|
| 128³ main 0 | 349 | 0 | 5.86 | 7.17 | 4.32 | 17.36 | 10.35 | 27.71 | **0.0757** | 0.06479, 0.02099, 0.01702 |
| 128³ main 10 | 349 | 34 | 5.70 | 6.52 | 4.05 | 16.28 | 13.50 | 29.78 | 0.0704 | same |
| 128³ main 25 | 349 | 13 | 5.70 | 6.60 | 4.04 | 16.35 | 12.07 | 28.43 | 0.0738 | same |
| 128³ main 100 | 349 | 3 | 5.73 | 6.86 | 4.05 | 16.65 | 10.78 | 27.43 | 0.0764 | same |
| 128³ bump 0 | 349 | 0 | 5.88 | 7.17 | 4.32 | 17.37 | 9.44 | 26.81 | **0.0782** | same |
| 128³ bump 25 | 349 | 13 | 5.69 | 6.60 | 4.06 | 16.35 | 10.71 | 27.06 | 0.0775 | same |
| 192³ main 0 | 636 | 0 | 20.16 | 24.71 | 14.07 | 58.96 | 29.71 | 88.66 | **0.0798** | 0.04758, 0.01434, 0.01248 |
| 192³ main 25 | 636 | 25 | 19.16 | 21.89 | 13.07 | 54.13 | 33.02 | 87.15 | 0.0812 | same |
| 192³ main 100 | 636 | 6 | 19.25 | 22.57 | 13.10 | 54.93 | 30.42 | 85.35 | 0.0829 | same |
| 192³ bump 0 | 636 | 0 | 20.17 | 24.71 | 14.11 | 59.00 | 26.70 | 85.70 | **0.0826** | same |
| 192³ bump 25 | 636 | 25 | 19.02 | 21.90 | 13.14 | 54.06 | 30.10 | 84.17 | **0.0841** | same |
| 256³ main 0 | 919 | 0 | 46.74 | 58.41 | 33.05 | 138.35 | 66.74 | 205.09 | **0.0818** | 0.03774, 0.01074, 0.00990 |
| 256³ bump 0 | 919 | 0 | 46.88 | 58.49 | 32.89 | 138.41 | 59.90 | 198.31 | **0.0846** | same |
| 256³ main 25, main 100, bump 25 | — | — | | | | | | | **out of memory** at the first re-sort: `order_keys`, 890.2 MiB | |

The 192³ rows are means of two rounds; they agree within 1.2 %. The second round of 192³ main 25 had one stuck update,
repaired locally (52 cells).

**What the order buys the hydro.** Yes, the hydro's gathers gain.

| | sweep | fluxes | update | hydro |
|---|---|---|---|---|
| 128³, every = 25 | −2.7 % | −8.0 % | −6.5 % | −5.8 % (−1.0 ms) |
| 192³, every = 25 | −5.0 % | −11.4 % | −7.1 % | −8.2 % (−4.8 ms) |

The gain grows with the run's length (349 steps at 128³ against 636 at 192³): the Morton order the run starts with
decays as the blast moves cells. The mesh's own kernels gain little in Sedov.

**What a re-sort costs.** The mean mesh time per step rises by:
- 1.72 ms per step at 128³ over 13 re-sorts: about **46 ms a re-sort, 22 ns/cell**;
- 3.3 ms per step at 192³ over 25 re-sorts, and 0.7 ms over 6: **75-84 ms a re-sort, 11-12 ns/cell**.

The count includes luna-cpp's `follow_resort`, which allocates a copy per carried array. A re-sort therefore costs
about one whole step (12.5 ns/cell). At every 25 updates it eats the hydro's gain at 128³; at every 100 the net is +0.9 %
(128³) and +3.9 % (192³). Projected to 256³ (919 steps, more decay), if it fit: about −11 ms of hydro per step against
about 2 ms of re-sort cost at every 100. Unmeasured, because it does not fit.

**Memory.** A moving 256³ run holds 40.2 of 42.4 GB. The re-sort's key array (890 MiB, about 53 B/cell), plus the
copies of `follow_resort`, do not fit. A re-sort for 256³ needs the in-place permutation, or the memory reductions of
the profile note, first.

**Bits.** Every re-sort changes the bits (the Q hash differs in every row). Field L1 of rho, v_r and P equals the
no-re-sort run to every printed digit at all three sizes. Steps and fallback counts are unchanged (163,811-163,824 at
128³).

**KH 2D.** `voronoi::Mesh<2>` has no layout and no re-sort (`voronoi_mesh_2d.hpp`, at both pins), so `--every` does not
apply. `hydro_kh2d 512 --moving` to t = 1.5: 4239 steps, the same hash `8b8351186edac5d3`, totals and M = 0.147969748
with both pins; 206.8 against 207.2 M cell updates/s.

### What the pin bump changes (voronoi-cpp `abd3d39` → `1741a1a`)

- **Speed.** The mesh is 9-10 % faster per step at every size (one-pass `cell_sums` with the stored `|A·d|`, the
  `dirty_rings` kernel, a CUB select, and incremental lists up to n/2). The whole step is +3.3 to +3.5 %. The hydro is
  unchanged.
- **Default.** `Layout::every` defaults to 25, and `Layout::flips` and `at_build` are new. A build no longer re-sorts
  unless `at_build` is set; at `abd3d39`, any re-sort setting sorted at the build too.
  - `hydro_sedov` sets `every` from its own flag (default 0), so its runs do not change.
  - `hydro_wave3d` and the 3D tests pass `Layout{}` through `FV::fast_layout`, so they would re-sort every 25 updates,
    with other bits. `FiniteVolume::follow_resort` supports this, but the hashes in docs and TESTING would move.
  - A moving 256³ run with any re-sort runs out of memory, so luna-cpp should keep re-sort off by default until the
    re-sort fits.
- **Memory.** `face_pyramid` adds 8 B a face (about 64 B/cell). The 256³ moving run still fits with re-sort off
  (job 32530543).
- **Bits.** Sedov's Q hash changes (128³: `c98dfc03…` → `2cc861e3…`). Field L1 is equal to all printed digits. KH 2D is
  bit-identical.
- **Build.** luna-cpp `73f763a` compiles against `1741a1a` without changes (`hydro_sedov`, `hydro_kh2d`, the toy).

## 2. Overlap: which phases are independent, and what concurrency buys

**Dependencies of a moving step** (`finite_volume.hpp`, `step_moving`; `voronoi_mesh.hpp`, `update`):

| phase | reads | writes | needs first |
|---|---|---|---|
| sweep (gradients, w) + time-step reductions | prims, mesh positions, centroids, face centroids, \|A\| per face, lists | gradients, w; dt to the host | pass 2's update (prims) |
| `keep_centroids` (quantises x and w) | x, w, dt | x, w, old centroids | dt |
| pass 1: fluxes + update on the mesh of t^n | prims, gradients, w; **mesh positions, owner/neighbour, area, face centroid, centroids; lists (update)** | flux rows (in the mesh's spare ring pool), Q | `keep_centroids` |
| mesh `update()`: quantise, `screen`, repair rounds | x (new), tetrahedra | **mesh positions** (first kernel), tetrahedra, circumcentres | drift, so dt and w |
| mesh `geometry()`: rings, face numbering, `faces` | tetrahedra | **owner/neighbour, area, face centroid, ring pool (incl. the spare)** | repair |
| mesh `update_cells()` | faces | **lists, cell centroids, volumes** | `geometry()` |
| pass 2: fluxes + update on the mesh of t^n+1 | prims, gradients, w, old centroids, new mesh | flux rows, Q, next prims | `update_cells()` |

- The sweep cannot overlap the mesh update of the same step: the drift needs w and dt from the sweep.
- Splitting w and dt out of the sweep would let the mesh start right after a short w/dt pass. w needs only the largest
  face angle per cell, which pass 2's flux kernel could take with a max per cell: a max does not depend on order, so it
  stays deterministic. dt still needs the face pass after pass 2's update.
- With that split, the mesh update could run beside the gradient sweep and pass 1, which is the toy's second case.
- **Pass 1 is independent of the mesh update** if it reads the mesh of t^n from somewhere the update does not write:

| what overlaps pass 1 (and the sweep) | copies to keep | B/cell |
|---|---|---|
| the repair only (quantise, `screen`, rounds; `geometry()` waits on an event after pass 1's update) | old positions (the mesh quantises them in place first); the hydro's `x` before the drift is that copy if the drift writes a new array | 24 |
| the whole mesh update | the above + face owner/neighbour, area, face centroid (56 B a face, 7.95 faces a cell) + lists (68) + the flux rows in an array of their own (the spare ring pool is rewritten by `geometry()`) | about 860; a 256³ run would need about 3160 B/cell and does not fit |

Neither version allows a re-sort in the overlapped window: a re-sort permutes everything, so a re-sort step would run
serially.

**The toy** (`moving_overlap_toy 128`, job 32529847, 12 trials, medians):
- mesh A carries a moving Sedov-like run;
- mesh B, on a second stream from `Kokkos::Experimental::partition_space`, toggles between the positions of t^n and
  t^n+1 of A's next step (315 flips per update);
- H, the hydro work (launches only), goes on stream A, and B's `update()` + `update_cells()` is driven right after.

| case | H alone | mesh alone | serial | concurrent | saved |
|---|---|---|---|---|---|
| pass 1 (fluxes + update) | 4.92 ms | 9.42 | 14.32 | 14.09 | **0.23 ms** (5 % of the shorter) |
| sweep + pass 1 | 9.92 | 9.42 | 19.29 | 19.00 | **0.30 ms** (3 %) |

- Kokkos 5 launches through kernel parameters (`KOKKOS_IMPL_CUDA_USE_GRID_CONSTANT`), not through constant memory, so
  there is no global launch lock between streams.
- nsys of the same toy (`toy-32529847.nsys-rep`, 3 trials of each case) shows kernels from both streams resident at
  once for 6.3 ms of 1043 ms of kernel time, about 1 ms per concurrent window.

**Why so little.** Each large kernel has a 2.1M-thread grid and runs at its occupancy limit, set by registers:
- sweep 118 registers, 23/25 % warps;
- fluxes 96, 25/25 %;
- `faces` 78, 34/38 %;
- `cell_sums` 60, 47/50 %;
- `update` is at 83 % of DRAM peak.

Such a kernel fills every SM's register file for its whole duration, so the other stream's blocks only get in at the
tails. Low occupancy here is a register limit, not idle SMs: two such kernels cannot share an SM. What concurrency can
hide is the mesh's size-free work (repair rounds at 3 % warps, scans, the 0.87 ms of idle gaps): about 2 ms of the step
at most. The toy, which hides it ideally (hydro enqueued first), recovers 0.3 ms.

**Estimate for the real step.** The repair-only overlap (24 B/cell) would save about the toy's 0.2-0.3 ms; the
whole-update overlap would also save at most that, at about 860 B/cell. **Not worth its code: dropped.** (A CUDA graph or
device-side counts for the repair rounds, voronoi-cpp's lever 3, removes the same idle time without a second stream.)

## 3. Mixed precision in the hydro

**What exists.**
- `Precision<Geometry, Gradient, Flux, Riemann>` (`src/hydro/precision.hpp`).
- The default `grad32`: gradients, limiter and face-state change in float, with W double and W + (float change), so a
  uniform state stays exact.
- Presets: `grad16` (FP16 gradient rows), `single` (float fluxes and Riemann solve), `mixed` (float face rows),
  `low`, `riemann32`.
- LUNA's `hydro_recon32` (`/raven/u/uli/LUNA`, `muscl_hancock.py`: `Wp = W_pad.astype(float32)`) casts W itself to
  FP32 for slopes, predictor and face states, with FP64 fluxes and update. It differs from FP64 by 2e-7 to 3e-6. It is
  less careful than our `grad32`: absolute FP32 states.

**The constraint that decides** (docs/measurements.md, "Precision options with the levers", and the `riemann32` rows):
anything that rounds an absolute state or flux to float loses the 3D sound wave of amplitude 1e-6:
- `single` and `riemann32`: L1/amp 1.25 moving, 1.6 static, against 3.7e-3;
- `mixed`: doubles it moving;
- Sedov, the vortex and the 1e-3 wave are unchanged to all printed digits with every option.

Float fluxes are the tempting one: `update` 4.3 → 2.0 ms. But the momentum flux P·A of a face is large against a 1e-6
perturbation, and float rounding of each face's row (6e-8 P·A) is 6 % of the wave's flux every step. No reference
subtraction avoids it without re-reading the geometry in `update`.

**Gathered bytes per cell per moving step that could be float while staying exact enough** (estimates; "reads" counts
the passes that gather the field):

| field | now | could be | reads per step | DRAM B/cell saved (est.) | keeps the 1e-6 wave? | measured before |
|---|---|---|---|---|---|---|
| gradient row | 64 (15 float, padded) | 32 + 4 (FP16 + exponent) | written by the sweep, gathered by both flux passes | about 100 | yes (`grad16` matched double on every test) | `grad16` +2-4 % |
| face centroid (relative to the owner) | 24 a face | 12 (`Layout::float_centroids`) | sweep's limiter, both flux passes, mesh `cell_sums` | about 95 per read, about 300 | expected yes: an offset of 6e-8 h moves a face state by grad·δr | mesh +1-2 %; hydro not measured |
| sound speed and radius in the primitive row | 16 of 56 | 8 (row 48 B) | sweep, both flux passes, face step | about 30-40 | yes: they feed only the time step and w | no |
| w | 24 | 12 as int32 grid steps (w = k · step / dt, k an integer already) | both flux passes (both sides), drift | about 25-35 | exact: the same bits | no |
| \|A\| kept for the sweep | 8 a face | 4 | sweep | about 32 | yes (weights and the angle test) | no |
| cell centroid offset | 24 | 12 | sweep, flux passes | about 30 | yes | no (a voronoi-cpp change) |
| primitive W, stored fluxes, Riemann solve | 40, 40 a face, — | float | — | 300+ | **no** | `single`, `riemann32`: wave lost |

**Time.** The flux passes and the sweep wait on gather latency, not bytes, so the saving is below the bytes'
proportion. The two measured items gave +2-4 % (`grad16`) and +1-2 % (float centroids, mesh only). The whole safe set:
about **1.5-2 ms of 25.4 (6-8 %)**, and 40-130 B/cell less, depending on what the mesh stores.

**The accuracy check that decides each lever:**
- the 3D sound wave at amplitude 1e-6 and 1e-3, moving and static (L1/amp against 3.7e-3 and 4.3e-3);
- the vortex ladder 64-256 (order);
- Sedov 128³ field L1.

On those, compare GPU time to the same error, as for `grad32`. KH 2D runs double and is unaffected.

## 4. One flux pass per step

**History.**
- The moving step started as one pass in voronoi-cpp (46f69f7, 2026-10-30, the owner's choice).
- Two passes came in luna-cpp ffa57e0 (2026-11-05), with `--integrator=one-pass` kept.
- One pass was removed in every dimension in a46f384 (2026-11-10), after the owner's decision on #23 (2026-11-09):
  "there is one scheme, MUSCL-Hancock. On a moving mesh it is done with fluxes on the mesh at both ends of the step".
- The last code with one pass is `9480e7d` (`FaceFlux::side`, `default_integrator`).

**What it computed.**
- One flux per face, on the mesh of t^n (areas, normals and centroids at the start).
- States W − dt/2 A(W) g + g (r + dt/2 w_face), full dt.
- Then one mesh move, with volumes from the new mesh.

**Why it went** (`research_notes/two_pass_2026-11-05.md`, `stage2_2d_2026-11-05.md`).

| test | one pass | two passes |
|---|---|---|
| 3D vortex, L1 rho, nx 64 / 128 / 256 | 2.17e-3, 1.20e-3, 5.87e-4: rate 1 | 4.43e-4, 9.59e-5, 3.33e-5: rate 2.2, then 1.5 |
| GPU s to vortex rho 6e-4 | 140 | under 1.5 (90× faster) |
| sound wave, jitter 0.25 (gate nx 24, 48) | rate −0.03 | rate 1.73 |
| KH 2D, max \|M/M_ref − 1\| at N = 2048 | 4.0e-4 (stalls from N = 1024) | 4.7e-5 |
| Sedov field L1 rho | 128³ 0.0629, 256³ 0.0369 | 0.0648, 0.0377 (no gain; 8× more fallbacks) |

Speed of one pass: 80.0 against 63.5 M cell updates/s at 128³ (+26 %), 87.9 against 67.5 at 256³. Pass 2 is all of the
difference; the mesh cost is the same.

The diagnosed cause is geometry at the start of the step under non-rigid mesh motion (voronoi-cpp
`dim-1d-diag:research_notes/1d_moving_diagnosis_2026-11-05.md`, notes 23, 24, 64): a state at rest kept a floor of
6-7e-5 that did not fall with N.

**Two things were never tried:**
- one pass with geometry at the half step (AREPO 2010's idea). It needs a mesh at t^n+1/2, a second mesh update per
  step (about 9.4 ms), which costs more than pass 2 (about 5.5 ms). voronoi-cpp's
  `research_notes/timestepping_gadget4_arepo2.md` set it aside for that reason;
- one pass in 3D with #23's quantised face velocity. In 1D, #23 found that with the quantised face velocity "one pass
  and two passes both converge", but 2D and 3D one pass was removed before 44467a3 landed.

**Worth revisiting?** Only as a test of a day: build `9480e7d`'s one-pass flux onto main's quantised face velocity and
run the vortex 64-256, the sound wave at jitter 0.25, and KH 2D 512-2048. If the vortex rate reaches about 2, one pass
is worth +20-25 % on the whole step, the largest structural lever found, at −21 B/cell. If it stays near 1, as the 3D
diagnosis predicts, close it.

The earlier "reuse the half step between passes" variant (profile_2026-11-06) made the step 1.5-2.6 % slower and is
refuted.

## Rows for tried.md

| Change | Effect | Bits | Kept? | Reason |
|---|---|---|---|---|
| Mesh re-sort every 25 or 100 updates (`--every`), Sedov whole runs | hydro −6 % (128³) to −8 % (192³), every kernel; each re-sort costs 11-22 ns/cell; whole run −2.5 % to +3.9 %; 256³ out of memory | differ, L1 equal to printed digits | off (luna-cpp's default) | the gathers gain from the order, but a re-sort costs about a step and needs 890 MiB more than a 256³ run has |
| Mesh update on a second stream beside the sweep and pass 1 (toy) | 0.23-0.30 ms saved of 14-19 ms | — | dropped | each large kernel fills every SM's register file; only tails and the repair's small launches overlap |
| Pin voronoi-cpp `1741a1a` with re-sort off | mesh −9 to −10 %, whole step +3.3 to +3.5 % at 128³ to 256³; +64 B/cell | differ, L1 equal to printed digits; KH 2D equal | recommended | step-2x levers 2, 4, 5 and the lists up to n/2 |
