# A fused moving step within the two-pass scheme: design and prototype, 2026-11-19

Goal (the owner): the whole moving step (voronoi-cpp mesh update plus luna-cpp hydro), averaged over a run, at
0.2-0.3 G cell updates/s in double on one A100. At 128³ that is 10.5 ms a step (0.2 G) to 7.0 ms (0.3 G). The scheme
stays as it is: MUSCL-Hancock with two flux passes, on the mesh of t^n and on the mesh of t^n+1, same accuracy. Static
meshes are ignored. Precision levers are another branch's (`precision-levers`).

Branch `fused-step` from luna-cpp main `68d1e65` (voronoi-cpp pin `abd3d39`), worktree `/raven/u/uli/luna-cpp-fused-step`
(`/raven/u/uli/luna-cpp-fused` already holds branch `fused-passes`, the design note of this morning, d029454, which this
note supersedes for the update and the sweep).

Numbers without a job id are from the profile of 2026-11-18 (`research_notes/profile_2026-11-18.md` on branch
`profile-2026-11-18`, Nsight Compute step 10, 128³, caches flushed per kernel) and from the precision levers' tip
(`docs/measurements.md` on branch `precision-levers`, job 32545389, fenced phases, 128³: step 23.28 ms = sweep phase 5.51,
fluxes 5.03, update 4.23, mesh + cells 8.37, rest 0.14). One A100 at 1305 MHz. At 128³ 1 ms of a step is 0.477 ns/cell,
and 1 B/cell of DRAM traffic takes 1.53 µs at 1.37 TB/s.

## 1. Every pass over gathered data in a moving step today

"Gathered" means rows of other cells (or faces) read through an index. DRAM bytes per cell are read + write from
Nsight Compute; for the two passes of `fluxes` and `update` the per-launch values of the same profile
(`ncu_luna_moving_128-32521642.csv`). Rows of the main branch; the precision levers shrink some rows (in brackets).

| # | kernel (loop) | ms | DRAM B/cell r + w | gathers, per item | streams | writes |
|---|---|---|---|---|---|---|
| 1 | `hydro::sweep` (cell, its list twice: fit, limiter) | 4.96 | 667 + 87 | per list entry: the other cell's primitive row (56 B [48]), position (32), centroid (24); the face's \|A\| (8, kept by pass 2), face centroid (24 [12]) | list (68), own rows | gradient row (64 [32]), w (24) |
| 2 | `hydro::time_step` (face terms, then cell terms, one reduction) | 0.77 | 286 + 19 | per face: both sides' primitive rows (v, c, r) and positions | owner/neighbour | dt to the host |
| 3 | `keep_centroids`, `drift`, mesh quantise (2) | 0.71 | 221 + 157 | none | x, w, centroids | x, w, old centroid |
| 4 | `hydro::fluxes`, pass 1, mesh of t^n (face) | 2.85 | 822 + 338 | both sides' primitive rows, gradient rows, w, positions, centroids | owner/neighbour (8), area (24), face centroid (24 [12]) | flux row (40 a face: 318 B/cell) |
| 5 | `hydro::update`, pass 1 (cell, its list) | 2.1 | 1109 + 47 | per list entry: the face's flux row, 40 B in two 32-B sectors, in face order | list, Q | Q |
| 6 | mesh `screen` (tetrahedra) | 1.93 | 271 + 253 | four corners' positions, the opposite vertices | tetrahedra | circumcentres, flags |
| 6' | mesh repair (about 80 flips in Sedov; 30 launches) | 1.22 | 7 | — | — | — |
| 6'' | mesh `faces` (face: its ring) | 2.21 | 579 + 394 | circumcentre per ring entry | rings | area, face centroid, \|A·d\| |
| 6''' | mesh `cell_sums` (cell, its list), lists, scans | 2.12 + 1.11 | 625 + 104 | per list entry: face rows, the other position | lists | volume, centroid |
| 7 | `hydro::fluxes`, pass 2, mesh of t^n+1 (face) | 3.31 | 893 + 473 | as pass 1, plus old centroids | as pass 1 | flux row; \|A\| per face for the next sweep (64 B/cell) |
| 8 | `hydro::update`, pass 2 (cell, its list) | 2.3 | 1109 + 141 | as pass 1 | list, Q, volume | Q, the next primitive rows |

Six of these are the hydro's (1, 2, 4, 5, 7, 8) and three the mesh's (6, 6'', 6'''). Each reads what the one before it
wrote for the whole mesh (500 MB to 2 GB at 128³), so every pass meets its inputs in DRAM, not in the 40 MB of L2.

**What the passes have to wait for.** A fusion can only cross a dependency that is local, i.e. a cell or face waiting for
its neighbours. Three dependencies of the step are global:

1. **dt** (a minimum over all cells) between the sweep and pass 1: pass 1 uses the quantised w (whole grid steps over dt)
   and dt / 2.
2. **The mesh update** between the passes (voronoi-cpp's whole-mesh kernels).
3. **dt of the next step**, after the next sweep.

Everything else is local: the update of a cell waits for its faces' fluxes; a face's flux waits for both cells'
gradients and w; the sweep of a cell waits for its neighbours' new primitives.

So the gathered chains that can run as one kernel are:
- pass 1: fluxes → update;
- pass 2: fluxes → update → **the next step's sweep** (and its time-step terms).

The sweep cannot be fused *forwards* into pass 1 (dt lies between them). It can be fused *backwards* into pass 2 of the
step before, where its inputs (the new primitives, the mesh of t^n+1) are produced. Then a step is two hydro kernels and
the mesh update.

## 2. How a fused kernel orders its work: face blocks, buckets, flags

The measured history rules out every fusion that groups the face evaluations by cell:
- per-cell fluxes and update (each face twice): 2.4-3.6× slower;
- owner loops (each face once, by its owner's thread or lanes): flux passes 2-3× slower;
- atomics: run-to-run bits (rejected by the owner).

The flux evaluation is fast only as one thread per face over faces in face order.

What made the update a separate kernel was the global wait: "each neighbour kernel needs all faces' fluxes first"
(measurements.md, "Face reads once per step"). That wait is only needed per cell, and it can be ordered inside one kernel.

**The scheme** (the same idea as CUB's decoupled look-back and stream-K):

- **Face blocks.** The faces are cut into blocks of FB consecutive face numbers (FB = 1024). Block b computes faces
  [b·FB, (b+1)·FB) one thread per face, exactly as `hydro::fluxes` does now, and stores the flux rows.
- **Buckets.** Each cell is assigned to the block holding the highest-numbered of its faces, mb(i). Bucket b is the list
  of cells with mb(i) = b. Every face of such a cell lies in a block ≤ b. The buckets are built once per mesh, i.e.
  once a step, after `update_cells()`; pass 1 of the next step reuses them.
- **Tickets and flags.**
  - A team takes its block number b from a global ticket counter, so blocks start in increasing order.
  - After its flux phase it publishes `flag[b] = epoch` (fence, barrier, release).
  - It then waits for the flags of the blocks in [low(b), b), where low(b) is the lowest face block of any cell in
    bucket b. It reads its cells' flux rows through L2 (`ld.global.cg`, so no stale L1 line).
  - It updates bucket b's cells in list order, exactly as `hydro::update`.
- **No deadlock.** A team waits only for lower tickets, which have already started and wait only for lower ones still.
- **Faces between blocks.** No halo, no overlap and no recomputation: every face is computed once, by its block; every
  cell is updated once, by its bucket's team, after every block that holds one of its faces. A face between two cells
  of different buckets is read by two teams, each after the flag of the face's block.
- **Determinism.** Every value is computed by one thread from the same inputs as now, and the sums run in list order.
  The order in which blocks run changes only who waits and when.
  - Integer atomics are used for scheduling only (the ticket, the flags) and for the fallback count. They are never
    used for data.
  - **Expected bits: the same as `--update=face`**, unless the compiler contracts the inlined flux differently in the
    new kernel (checked by the Q hash).
- **Why it should be faster.** Today's update reads each 40-B row twice from DRAM, two sectors each time: 1109 B/cell
  against a need of about 500, at 83 % of peak. In the fused kernel a cell is updated moments after its faces'
  blocks: its own block's rows were written by the same team, and most of its other rows by the teams just before it.
  Those reads come from L2, whose bandwidth is about 3× DRAM's.
  - The writes of the rows remain: 318 B/cell, written back when L2 evicts them.
  - The gain therefore depends on how close a cell's faces are in face number, i.e. on the spread mb(i) − f/FB. The
    prototype measures that distribution.

## 3. The candidates, costed

128³ ms are against the precision-levers tip (23.28 ms). 256³ ms are scaled by the measured ns/cell, which is the same
at both sizes to 1-2 % (profile note): 1 ms at 128³ ≈ 8.1 ms at 256³. "Regs" is the fused kernel's register count
against today's kernels (fluxes 96, sweep 118, update 44).

| candidate | bytes saved per cell | expected ms saved at 128³ / 256³ | registers, occupancy risk | faces between blocks | determinism, bits | memory B/cell |
|---|---|---|---|---|---|---|
| **F1. Flux + update in one kernel per pass** (face blocks, buckets, flags) | the update's row reads from DRAM: up to about 640 of 1109 per pass (the rest are list, Q, prims); the rows' writes stay | 1.5-2.7 / 12-22 (update 4.23 → about 1.5-2.7 for both passes; bucket build +0.1-0.2) | the flux's 96 dominate; the update phase runs at the flux's occupancy (25-31 %), enough for L2-latency loads; low risk | none: face blocks, flags | same bits as `--update=face` expected; deterministic | +4 (bucket cell lists) + 12 B a block |
| **F2. Pass 2 + the next sweep + the time-step terms in one kernel** (sweep buckets: a cell after all its neighbours' updates) | the sweep's gathers of new primitive rows and the mesh rows pass 2 just read, from L2: about 300-450 of 754; the time step's own 305 | 1.4-2.2 / 11-18 (sweep 4.9 → about 3.2-4.0; `time_step` 0.77 → about 0.1) | **high**: 118 registers for the whole kernel. Pass 2's flux phase at 118 instead of 96 keeps 16 warps per SM at 256-thread teams, but loses 4 at 128-thread teams; a sweep above 128 halves its warps (measured: deeper pipelining 122-135 registers, slower) | as F1, plus a second flag per block (updates done) | sweep the same code; dt the same minimum of the same terms (a face's term from each side, d and vsig exact negations), so the same bits expected | +4 (sweep buckets) |
| F3. `keep_centroids` and `drift` in pass 1's update phase (the flux phase quantises w per side on the fly, same arithmetic) | 378 streamed | 0.3 / 2.4 | small | — | same bits | 0 |
| Gradient sweep + flux pass 1 (as the brief lists it) | — | not possible: dt, a global minimum, lies between them (quantised w and dt / 2). F2 fuses the sweep backwards instead | — | — | — | — |
| Fluxes summed per cell, no stored rows, no atomics | 318 written + 1109 read | measured: slower. Per cell, each face twice: 2.7× (moving 10.38 → 28.3 ms); owner loops 2-3× | — | recomputation of every face | deterministic | −318 |
| Flux rows kept in shared memory only (no rows in DRAM) | +318 writes per pass | a team that holds 128-256 cells sees 30-60 % of its faces cross to other teams: they must be recomputed (+30-60 % flux work) or stored anyway. Smem caps a team at about 4000 rows per SM | 1-2 teams per SM at the flux's registers: sync bubbles | redundancy or stored crossing rows | deterministic | −318 only with a compact array for crossing rows (−about 200) |
| Face geometry computed where it is read (R14) | −382 stored, but ring + circumcentres read instead | measured: flux pass 2.78 → 4.56 ms, sweep 4× slower, R14 buys memory not time | — | — | same bits | −394 |
| Shared-memory or warp staging of a block's primitives and gradients | L1 already serves 78-89 % of the flux and sweep gathers | small; the measured team-scratch sweep was slower (sums in shared memory, 4.78 → 5.77 ms) | team launch, barriers | halo staging | same | 0 |
| L2 chunking by launches (the `fused-passes` note, D) | as F1 | as F1 minus 2 launches per chunk (about 0.6 ms at 64 chunks) and the tails of small launches | — | dependencies far apart in Morton order break a fixed lag | same | 0 |

F1 is the most valuable first prototype:
- the largest expected saving at the lowest register risk;
- the same bits as the default path;
- the scheduling it builds (face blocks, buckets, flags) is what F2 needs.

F2 is the second lever. F3 is small: the drift alone was measured folded into pass 1's update before, with no change.

## 4. ms budget at 128³

Three columns:
- today (the precision levers' tip, fenced);
- the fused design at the estimates above;
- what 0.2 G (10.5 ms) needs.

The mesh at its step-levers speed: voronoi-cpp `step-levers` 242d218 is 1.17-1.21× faster than step-2x (1741a1a) on
500-step benches. In Sedov the repair is small, and `screen` (−18 to −21 %), `small_rounds` (the repair's 30 launches
into one) and `scan_starts` act. Estimate: 8.37 → about 7.0-7.5 ms (measured in a Sedov run below).

| phase | today | fused (F1 + F2 + F3), est. | needed for 10.5 ms | what the "needed" column assumes |
|---|---|---|---|---|
| mesh: screen, repair, faces, cell sums, lists | 8.37 | 7.0-7.5 (step-levers) | 4.3 | every mesh kernel at about 80 % of DRAM peak on its least bytes (profile SoL 3.6 ms in Sedov), the repair and scans at no overhead |
| pass 1: fluxes + update (+ keep_centroids, drift) | about 2.8 + 2.1 + 0.4 = 5.3 | about 3.6 | 2.3 | the flux arithmetic at about 45 % of FP64 peak (today 23-28 %), the update phase free under it |
| pass 2: fluxes + update + next prims | about 2.3 + 2.1 = 4.4 | about 3.0 | 2.0 | as pass 1 |
| sweep + time step | 5.51 | about 3.4 | 1.8 | the sweep at about 2× its present occupancy-limited speed |
| rest (primitives, read-backs) | 0.14 | 0.1 | 0.1 | |
| **step** | **23.3 (0.090 G)** | **17.1-17.6 (0.119-0.123 G)** | **10.5 (0.200 G)** | |

**Is 0.2 G reachable?** Not with these fusions and the mesh at its step-levers speed. They are worth about 5-6 ms of
the hydro's 15, which gives about 0.12 G.

0.2 G needs all three of:
- **the mesh at about 4.3 ms**, about 1.7× faster than step-levers: every mesh kernel at its bytes, about
  2.6 ns/cell of the profile's mesh levers;
- **the two flux passes at about 4.3 ms of arithmetic-bound work**, i.e. 6031 flop/cell at about 45 % of FP64 peak.
  The best flux kernel here reaches 23-28 %; its warps wait on gathers (long scoreboard 70 %) at 96 registers;
- **the sweep at about 1.5-1.8 ms.** The static tables showed 3.5 ms is possible when the sweep gathers one row per
  entry (72 registers). On a moving mesh they would have to be rebuilt each step.

The hydro at 6.2 ms and the mesh at 4.3 ms are each about at their speed of light. 0.2 G is a speed-of-light target for
the step, not a structural one: no restructuring within the two-pass scheme removes enough work to leave slack.

## 5. Requests to voronoi-cpp (not made; for the owner)

1. **Face numbers in cell order.** F1's L2 hits depend on a cell's faces having nearby numbers. Faces are numbered in
   tetrahedron-slot order and kept from step to step. A re-sort that numbers faces by their lower cell (in the cells'
   curve order) would maximise the hits; the prototype measures the spread first.
2. **Bucket lists from `update_cells()`.** The per-cell lists are built there. The highest face number of each cell's
   list (mb) and the cells grouped by it could be written in the same kernels instead of a hydro pass (about
   0.1-0.2 ms a step).
3. **`faces` → `cell_sums` with the same flag scheme** inside the mesh: cell sums read each face's rows right after
   `faces` wrote them, from L2 (the mesh's own F1).

## 6. Prototype

(Filled in below as the levers are measured, one per commit.)
