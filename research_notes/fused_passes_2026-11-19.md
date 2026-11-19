# Fewer or fused gathered passes within the two-pass moving step: a design, 2026-11-19

Design only; no code. The owner keeps MUSCL-Hancock on both meshes (two flux passes, half each) as it is; a single flux
pass is rejected for good. The question is which of the step's gathered passes can be fused or cheapened inside that
scheme, with estimated ms and risk.

Numbers are the moving Sedov step at 128³ from the profile of 2026-11-18 (`research_notes/profile_2026-11-18.md`,
Nsight Compute step 10, luna-cpp `2d08e1e`) unless a row cites another job; one A100 at 1305 MHz. At 128³, 1 ms of a step
is 0.477 ns/cell, and 1 B/cell of DRAM traffic takes 1.53 µs at the 1.37 TB/s peak.

## The passes of a moving step

A gathered pass reads, for each cell or face, rows of other cells through an index (a list entry, a face's two sides).

| # | pass | loop | gathers per item | ms | limited by |
|---|---|---|---|---|---|
| 1 | `hydro::sweep` (gradients, w) | cell, its list twice (fit, limiter) | neighbour's primitive row, position, centroid; \|A\|; face centroid | 4.96 | latency: 118 registers, 23 % warps |
| 2 | `hydro::cell_step` + `face_step` (dt) | cell; face | both sides' primitive rows and positions | 0.15 + 0.62 | face_step: one more pass over the faces |
| 3 | `keep_centroids` + `drift` + the mesh's two quantise kernels | cell (streaming) | — | 0.28 + 0.16 + 0.17 + 0.11 | bandwidth; four passes for one move |
| 4 | `hydro::fluxes`, pass 1 (mesh of t^n) | face | both sides' primitive and gradient rows, w, positions, centroids | about 2.9 | latency: 96 registers, 25 % warps |
| 5 | `hydro::update`, pass 1 | cell, its list | the face's flux row (40 B), in face order | about 2.1 | bandwidth: 83 % of peak on 2.4× the bytes it needs |
| 6 | mesh `screen`, repair, `faces`, `cell_sums`, lists | tetrahedra, rings, cells | corner positions, circumcentres, face rows | about 9 | voronoi-cpp's (profile note, mesh table) |
| 7 | `hydro::fluxes`, pass 2 (mesh of t^n+1) | face | as pass 1, plus the old centroids | about 3.3 | as pass 1 |
| 8 | `hydro::update`, pass 2 (+ next primitives) | cell, its list | as pass 1 | about 2.2 | as pass 1 |

Hard dependencies (any fusion must respect them):
- The sweep needs every neighbour's primitives of t^n (pass 2's update of the previous step).
- dt needs the sweep's w and every face's two sides.
- The drift needs dt.
- Pass 1 needs every neighbour's gradient (the sweep).
- Pass 2 needs the new mesh (6).
- Each update needs every face of the cell (its flux pass).

So, apart from the per-cell chunking in D below, each pass waits for the whole of the one before it.

## Candidates

### A. The face terms of dt inside the sweep (no `face_step` pass)

- **Idea.** The sweep already gathers, for every list entry, the neighbour's primitive row and the separation d. The
  face term of AREPO's rule needs only those plus the sound speeds:
  vsig_ij = c_i + c_j − (v_j − v_i)·d/|d|, and min over (|d| + r) / vsig.
  - Each cell takes the minimum over its own list and writes it to a per-cell slot (8 B/cell, scratch).
  - `cell_step`, already a per-cell reduction, reads that slot beside its own term.
  - The `face_step` pass over the faces goes.
- **Bits.** The same dt to the bit. Each face term is computed from both sides; d, dv and vsig are exact negations of
  each other, and the minimum does not depend on order.
- **Saves** `face_step`, 0.62 ms (2.4 %), minus the sweep's extra arithmetic: about 0.4-0.6 ms.
- **Risk.** Registers. The sweep sits at 118; at 128 its warps halve. Measured on 2026-11-18: deeper pipelining that
  added 8-14 registers made the sweep slower, and the reduction form of the sweep was much slower (4.97 → 7.74 ms).
  This design avoids the reduction (a plain store per cell), but the register count decides. Check with ncu before
  anything else.
- **Code.** About 30 lines.

### B. One kernel for the move: `keep_centroids` + `drift`, and an already-quantised input to the mesh

- **Idea.**
  - `keep_centroids` already computes each point's grid start k0 and its grid steps over dt; the drift later adds them.
  - Pass 1 reads the mesh's positions, not the hydro's `x`, so the new position can be written in the same kernel.
    That needs a second position array (24 B/cell) or reading the old position from the mesh; the mesh's own quantised
    copy is that.
  - The mesh then quantises positions that are already on its grid, twice (`voronoi::snap`,
    `exact_predicates::snap`). A voronoi-cpp entry point taking grid integers would skip both.
- **Saves.** `drift` 0.16 ms; with the voronoi-cpp entry point, also 0.28 ms of quantising. About 0.3-0.45 ms (1.5 %).
- **Bits.** Same (integer arithmetic).
- **Risk.** Low. Code: about 20 lines here plus an API in voronoi-cpp (theirs to make).

### C. Flux rows in list order: the update streams instead of gathering

- **Idea.**
  - Today the flux pass writes one row per face, and each update gathers its cell's rows through the list, by face
    number: `update` reads 2.4× the bytes it needs at 83 % of peak.
  - Instead, the flux pass writes each face's flux twice, signed, into the two list slots that name the face (the
    owner's and the neighbour's). The update then reads its cell's slots as one contiguous range.
  - The mesh would provide, per face, its two list positions (8 B a face, about 64 B/cell). voronoi-cpp fills the lists
    in `cell_face_fill` and sorts them in `cell_sort`, so it can write the inverse in the same kernels.
- **Saves.**
  - The update becomes a stream over about 16 × 40 B + Q per cell. At its bytes and 83 % of peak that is about
    1.3 ms a pass instead of 2.1-2.2.
  - The flux pass writes 40 B more per face, scattered (stores do not stall a warp the way loads do): about +0.2-0.3 ms
    a pass.
  - Net about 1.0-1.3 ms a step (4-5 %).
- **Bits.** Same. The update already sums in list order, and the rows hold the same values.
- **Memory.** +318 B/cell (rows in list order are twice as many as rows in face order) + 64 for the map. A moving 256³
  run is at 40.2 of 42.4 GB and would not fit. C needs the memory reductions first: the mesh's ring pool sized to use,
  `tet_centre` recomputed, repair state at its use; profile note, about 300-670 B/cell, voronoi-cpp's.
- **Risk.** Medium. The map must stay right through incremental list updates and re-sorts. One more mesh array.
- **Code.** About 60 lines here, about 80 in voronoi-cpp.

### D. L2-chunked schedule: sweep → pass 1, and pass 2's update → the next sweep

- **Idea.**
  - A100's L2 is 40 MB. A Morton chunk of about 32-64k cells, with its face and cell rows, fits beside its halo.
  - Today each pass streams the whole mesh through L2, and the next pass finds most rows evicted. The profile's L2 hit
    rates are 68-80 %, and DRAM is near need, so the bytes are already read about once.
  - Chunking would run the sweep on chunk k and pass 1's faces on chunk k − 1, whose neighbours' gradients are done
    (a 1-ring halo in Morton order: the chunk before). Rows written by the sweep would then be read from L2 by pass 1.
  - Likewise pass 2's update of chunk k, then the next step's sweep of chunk k − 1 (2-ring: the sweep reads the
    neighbours' new primitives).
- **Saves.** Unknown. These kernels wait on gather latency, not bytes. L2 hits shorten the latency (about 200-300
  cycles against about 500 for DRAM), but the profile shows L2 already serving most gathers. Optimistic: 10-20 % of the
  sweep and pass-1 fluxes, about 1-1.5 ms.
- **Costs.**
  - About 2 × (n / chunk) launches a step (64 chunks: 128 launches, about 0.6 ms at 5 µs), unless a CUDA graph or a
    persistent kernel with a work queue carries them.
  - The tail of each small launch (a chunk of 32-64k cells fills the A100 only about 2 waves deep).
- **Bits.** Same (each row computed as now).
- **Risk.** High.
  - The halo bookkeeping must be exact (a face whose two sides are in different chunks).
  - A re-sort or the drift of cells changes which chunk is which.
  - It is the most code: about 200 lines and a scheduler.
- **First step if pursued.** A toy that runs the existing sweep and pass-1 flux kernels per Morton chunk (ranges of
  cells and of faces numbered by owner) and measures L2 hit rate and time against the whole-mesh launches. No new
  numerics needed.

### E. Rejected within the two-pass scheme (and why)

| idea | why not |
|---|---|
| Pass 1's update deferred into pass 2's update (one list walk for both) | pass 1's rows are indexed by the old mesh's faces and walked through the old lists, which `update_cells()` overwrites; keeping the old lists and rows costs 386 B/cell, the same walk count |
| Fluxes summed per cell where they are made (no rows) | measured: every face computed twice, 2.4-3.6× slower (`--update=cell`, 4-16 lanes; docs/tried.md) |
| Fluxes added to both cells by atomics | measured: slower static, no gain moving, and the bits differ run to run; dropped by the owner |
| Owner loop (each cell computes its owned faces and adds them) | measured and refuted (docs/measurements.md, "owner sums"): the update's saving is smaller than any grouping of the face evaluations by cell costs |
| Sweep and pass 1 in one cooperative kernel (grid sync between the phases) | saves only launches; the grid must be resident (occupancy-limited), and a grid-wide sync per phase is the same dependency as two launches |
| Mesh update on a second stream beside the sweep and pass 1 | measured: 1-3 % (`research_notes/moving_structure_2026-11-18.md` on branch `moving-structure`) |

## Summary

| candidate | ms per step saved at 128³ (est.) | share of the step | memory | bits | risk | code |
|---|---|---|---|---|---|---|
| A. dt's face terms in the sweep | 0.4-0.6 | 2 % | +8 B/cell (scratch) | same | registers (118 → 128 halves warps) | about 30 lines |
| B. one move kernel, quantised input to the mesh | 0.3-0.45 | 1.5 % | 0 to +24 B/cell | same | low | about 20 + a voronoi-cpp API |
| C. flux rows in list order | 1.0-1.3 | 4-5 % | +382 B/cell (256³ needs the mesh's memory cuts first) | same | medium | about 60 + 80 lines |
| D. L2-chunked sweep → pass 1 (and update → sweep) | 0-1.5, unknown | 0-6 % | 0 | same | high | about 200 lines + scheduler; toy first |

**Total.** A + B + C is about 2-2.5 ms of 25.4 (8-10 %), with the same bits. D is a measurement question first.

**Where the step is now** (measured since the profile):
- The pin bump to voronoi-cpp 1741a1a: +3.7 % at 128³, +3.6 % at 256³ (branch `pin-1741a1a`).
- The four precision levers: −4.7 % and −5.5 % a step (branch `precision-levers`; fluxes 6.13 → 5.03 ms at 128³).
- Together the moving step runs at 0.090 (128³) and 0.099 (256³) G cell updates/s, 23.3 ms a step at 128³.
- A + B + C would bring it to about 21 ms, about 0.10 G. 0.2 G (10.5 ms) needs the mesh's own speed of light as well:
  8.4 ms of the step now (mesh update plus cell sums). voronoi-cpp's profile puts its own step, at its bytes, at about
  4.6 ms (bench, 0.1 spacings; an estimate).

**Re-sort, now cheap.**
- voronoi-cpp's branch `step-levers` has an in-place re-sort (`Mesh::permute_in_place`): 4.8 ms a re-sort at 128³ and
  a peak of 1994 B/cell, against the 46 ms and the +890 MiB key array measured on 2026-11-18. It is not on main yet.
- With it, re-sorting every 25 updates would cost about 0.2 ms a step at 128³ against the hydro's measured 1.0 ms gain
  (5.8 %, more on longer runs: 8.2 % at 192³). It would also fit at 256³.
- It is the cheapest gather lever of all and needs no fusion. luna-cpp keeps re-sorting off until it is on voronoi-cpp
  main, then measures `--every` 25 and 100 over whole runs again, with `follow_resort` also made allocation-free.

The mesh's 9 ms is the other large block. The hydro's eight passes cannot all go inside this scheme; each remaining one
is latency-bound at its register limit.

**Suggested order:**
0. Once voronoi-cpp's in-place re-sort is on main: re-sort on, measured over whole runs (not a fusion, but the largest
   gather lever left).
1. A: smallest, and measurable by ncu in one job; drop it if the sweep crosses 128 registers.
2. B: low risk; voronoi-cpp's API for quantised input can come later.
3. The chunking toy for D, before any design work on it.
4. C after the mesh's memory reductions make room at 256³.
