# Derivatives doing work: examples after astronomix (2026-11-23)

Branch `autodiff-examples` off `autodiff-l2` 3dd0288, worktree /raven/u/uli/luna-cpp-adx. [M] measured, [P] published (cited),
[I] inference or plan. Step 1 of 3: the survey of astronomix's published derivative examples and the picks.

## Step 1: astronomix, what it publishes

**What it is** [P]. astronomix (formerly jf1uids), L. Storcks, T. Buck (and N. Thuerey on the 2026 paper): a differentiable
(magneto)hydrodynamics code in JAX, 1D/2D/3D, finite volume (VL2 predictor-corrector, PLM, HLL/HLLC) and a fifth-order
finite-difference WENO-Z scheme with constrained transport, Pallas GPU kernels, multi-GPU.
- Repository: github.com/leo1200/astronomix, MIT licence. Docs: astronomix-mhd.web.app. PyPI `astronomix` (0.6.x).
- Papers: Storcks & Buck, arXiv:2410.23093 (jf1uids, NeurIPS 2024 ML4PS workshop); Storcks, Thuerey & Buck, arXiv:2607.18176
  ("Per Astronomix ad Astra", July 2026).
- Reverse mode throughout (`jax.grad`, adaptive time steps with online checkpointing and checkpointed while loops); forward mode
  (`jacfwd`, tangents) in the jf1uids wind sensitivity and the Gauss-Newton Jacobians of the KH study.
- **Clean-room.** MIT allows reading, but the rule here is stricter: we take problem setups and published numbers only, as
  written in their papers and docs; no code of theirs is copied or run. Nothing was downloaded.

**The published derivative examples** [P]:

| # | source | problem | differentiated w.r.t. | optimised / inferred | resolution, horizon | numbers reported |
|---|---|---|---|---|---|---|
| A | 2410.23093 | 1D radial adiabatic stellar wind (spherical, geometric source terms) | wind parameters (stellar mass M, v∞) | recover (M, v∞) from the final state; gradient descent on a summed absolute misfit | N = 401 | optimisation paths only; forward sensitivity dρ,dP,dv/dv∞ at v∞ = 2000 km/s by `jacfwd`, against central FD with Δv∞ = 0.1 km/s ("remarkably stable", a spike at the shock) |
| B | 2607.18176 §5.1, `sensitivity.py` | linearised acoustics, ρ = 1, c_s = 2, γ = 5/3, amplitude 1e-6, periodic | the whole initial perturbation (ρ, v), reverse mode | none: gradient of J = ½∫(ρ'² + v'²) against the exact Fourier-space functional derivative | 3D Gaussian (σ = L/10) N = 64, L = 10, t = 1.5; 1D sine k = 4π/L, t = 0.15, N = 16–256 | 1D gradient L1 error: FV (2nd order) 6.2e-1 → 7.2e-3 over N = 16–256 (O(N⁻²)); FD-WENO 3.4e-2 → 1.1e-6 over 16–128 (O(N⁻⁵)) |
| C | 2607.18176 §5.2, `shock_tube_sensitivity.py` | Sod, θ = (ρL, PL, uL, ρR, PR, uR) = (1, 1, 0, 0.125, 0.1, 0), γ = 5/3, L = 1, open walls | the 6 parameters θ, reverse mode | none: gradient of J = ½∫(ρ² + v² + P²) dx at t = 0.2 against the smaller one-sided FD | N = 200, 250 fixed steps of dt = 8e-4 | residual falls as O(h); at h = 1e-6: 5.9e-6 (FV VL2+PLM+HLLC), 7.2e-6 (FD-WENO) |
| D | 2607.18176 §5.3 | cost of reverse mode with checkpoints | — | — | 481 adaptive steps, A100 | Pallas FD adjoint 15–17× faster and ~10× less memory than native-JAX backward; no ratio to one forward stated |
| E | 2607.18176 §6.1, `eigen_initialization.py` | 2D KH, 300², periodic x, open y, density 10:1, M = 0.5, γ = 5/3 | the step's Jacobian, one Fourier mode in x, dense eigen-decomposition | the most unstable eigenmode as an IC (λ ≈ 0.99 + 1.5i) | to t = 4.04 ≈ 1.5 τ_KH | eigenmode grows from t = 0; a velocity kick first loses amplitude |
| F | 2607.18176 §6.2, `kh_recon.py`, `kh_shooting_notes.md` | 2D KH twin experiment: ρ = 1, tanh shear ΔV = 1, thickness δ = 0.02, M = 0.3 (P ≈ 6.67), γ = 5/3, periodic x, open y | 10 controls: cos and sin amplitudes of k_x = 2..6 in v_y, Gaussian envelope w = 0.04; truth at 1 % rms of ΔV | recover the 10 from the terminal velocity field (loss ½‖u − u_obs‖²); Adam (cosine decay), single vs multiple shooting; also Gauss-Newton/LM on 10 tangents | 256², T = 20 t_g (~730 steps) and 60 t_g (~2200), t_g = δ/ΔV = 0.02, adaptive CFL | example IC error 0.001 (single shooting, T = 20 t_g); 0.046 (multiple shooting, T = 60); SS-GN success (IC err < 0.1): 16/16, 15/16, 10/16, 4/16 at T = 60, 80, 100, 120; Adam at N = 128 1.8–3.6 s a step; GH200 |
| G | 2607.18176 §6.3, docs notebook | field-level inference: velocity field so the projected column density at t_end matches an image | the whole initial velocity field: 3 × 128³ ≈ 6.3e6 (paper, MHD) or 3 × 32³ = 98 304 (docs, hydro) | Adam, reverse mode through checkpointed steps | paper 128³, ~1100 steps, MSE 5.6e-6; docs 32³, Adam lr 0.05, 150 iterations, 10 checkpoints, loss 6.9e-5 → 3.0e-8 | no runtime or memory per gradient published |
| H | 2607.18176 §6.4, `solver_in_the_loop.py` | correction network trained inside the solver | network weights | training | — | not in the text we read |

**Their hardware and forward speed** [P]: A100 (H100 in brackets) for single-GPU; weak scaling 209–276 M cell/s per GPU at
fp32 (FD-Pallas, 3D sound wave, H100). No published cost of one gradient relative to one forward step, and no B/cell for
gradients; our cost numbers will compare against LUNA's JAX instead (LUNA's AUTODIFF.md: grad/forward 5.3–5.4 at 128³–256³,
JVP/forward 2.8–2.9, MI300A; to be remeasured on the A100 for like for like).

**Not like for like, whatever we pick** [I]:
- Scheme: our MUSCL-Hancock (one stage, HLLC, face-centroid or minmod/MC/van Leer limiter) against their VL2+PLM (two stages) or
  fifth-order WENO-Z with SSPRK4. Their FV numbers are the comparable ones.
- Walls: luna-cpp's 2D/3D runs on a periodic Voronoi box (no open walls). KH in y and the Sod tube in 2D become periodic doubles
  (a second interface far enough away that nothing reaches it by t_end).
- Mesh: our static 2D/3D mesh is a Voronoi mesh of a jittered or regular lattice, not a Cartesian grid; the regular lattice is
  the Cartesian grid as a Voronoi mesh.
- Moving: luna-cpp has moving derivatives in 2D only (1D has none: `FiniteVolume<1>` is static; 3D is in progress).

## Step 2: the picks

1. **Sod θ (example C), 1D static, then an inverse problem on it.** Exactly their setup (N = 200, γ = 5/3, 250 steps of 8e-4,
   outflow walls, J = ½∫(ρ² + v² + P²)), so the FD residual compares directly with their 5.9e-6 (FV). Then:
   - (b) sensitivity: dJ/dθ from 6 tangents and from 1 adjoint (the same number twice), and the adjoint's per-cell map dJ/dQ₀;
   - (a) recover θ from the final density field from a perturbed start, L-BFGS on our gradients, loss and |θ − θ_true| per iteration;
   - LUNA's JAX on the same problem (its 1D hydro, minmod, HLLC, the same fixed dt): gradients side by side and time per gradient.
   Why: the one published example with a hard number we can match setup for setup, and 6 inputs makes forward mode competitive.
2. **KH twin experiment (example F), 2D, static and moving.** 256², the 10 Fourier controls, Adam on the terminal velocity field,
   T = 20 t_g (the horizon where their single shooting recovers to IC error 0.001). Their walls are open in y; ours is a periodic
   double shear layer, the second layer unperturbed (or mirrored), said so in the figure. Why: 2D is where our moving derivatives
   exist, 10 controls give (c) both ways (10 tangents against 1 adjoint, time and B/cell per gradient), and it has a
   published success metric.
3. **Field-level inference (example G), 2D static and moving, and 3D static at 32³.** The initial velocity field (2 × 256² in 2D,
   3 × 32³ = 98 304 in 3D, their docs' size) optimised so the final column density (3D) or density (2D) matches a target image of
   our own. Why: the many-inputs-one-output case where only reverse mode is practical, so (c)'s other side; the docs' 32³ numbers
   (150 Adam iterations, 6.9e-5 → 3.0e-8) are the comparison. Turbulent driving for the start is replaced by a random field
   at the same rms Mach number (luna-cpp has no driving), stated.

Not picked: A (spherical 1D, luna-cpp has no radial geometry), E (dense eigen-decomposition of the step Jacobian: possible with
tangents but a different kind of work; later), H (needs a network inside the C++ step).

**Steps over many steps** [I]. The C++ API differentiates one step: `step_tangent(dt, dq)` advances dq beside Q;
`step_adjoint(dt, qbar)` expects Q at the start of the step. A rollout's adjoint therefore stores the states of each step
(256² × 4 doubles = 2 MB; 730 steps ≈ 1.5 GB, on the device or host) or checkpoints and recomputes. dt is fixed per run
(recorded in the forward and replayed), as in example C; CFL dt's dependence on Q is not differentiated.

## Step 1b: LUNA's own derivative examples (survey; LUNA scripts/examples/autodiff at 60cf841, read-only)

LUNA differentiates its production step with JAX (`luna.autodiff.rollout.build_simulate`: a `lax.scan` of the step under
`jax.checkpoint`), forward and reverse, through gravity (implicit adjoint of the FMG solve), cooling and radiation. Its examples:

| example | setup | differentiated w.r.t. | optimised | numbers on record |
|---|---|---|---|---|
| `luna_emergence`, blast driver (`blast_emergence_run.py`) | 2D, 256², periodic, γ = 5/3, MC, HLLC, FP64, uniform ρ = 1 at rest, 300 fixed steps (dt = 0.25 dx / c_s(e_max = 50)) | the per-cell internal energy e(x, 0) through a sigmoid to [1, 50]: 65 536 parameters | Adam lr 0.2, 200 iterations, loss mean((e(x, T) − target)²), target a rendered word in [1, 4] | figure only (GALLERY §2; 4 GPUs) |
| `luna_emergence`, turbulence driver | the same box, isothermal (thermostat each step), velocity on a 32² control grid, Mach 3 | 2 × 32² | Adam lr 0.15, 200 iterations, density target | figure only |
| `ic_inversion` (`ic_inversion_run.py`): jeans, cooling, sedov | 3D, 32³ default (256³ in the gallery, 2 GPUs); Sedov: 50 pc box, outflow, t = 10 kyr, dt differentiated (`autodiff_dt_mode="diff"`) | the log-perturbation δ of the IC density (energy for Sedov) on every cell | Adam, 80 iterations, loss mean((U(T) − U_obs)²) over all fields | gallery 256³: cooling r(k) = 0.5 at k ≈ 97, residual 0.90; gravity r(k) = 1, residual 0.02; an FD check on one voxel |
| `eta_recovery` (`m82_autodiff_run.py`) | the M82 wind: CC85 injection, cooling, external potential, 3D | (η_M, η_E), in log | Adam, 60 iterations, loss mean((U − U_obs)²) | circular test by design; no number on record |
| `corrector_training` (`kh_corrector_run.py`) | KH, 32² coarse against 128²/256² reference | CNN weights (1622–15 599) | Adam, 100 iterations | t = 3 density error −70 %, ~10× below coarse |
| tests and docs | Sedov 32³ forward mode against the analytic exponents (∂lnR/∂lnE = 1/5); AUTODIFF.md cost: grad/forward 5.3–5.4 (128³–256³), JVP/forward 2.8–2.9; MI300A | | | |

**What luna-cpp can match** [I]:
- **Blast emergence:** yes, 2D static and moving on the regular 256² lattice. Not matched: luna-cpp's 2D limiter is the
  face-centroid (cell-gradient) one, not LUNA's per-direction MC.
- **IC inversion, Sedov case:** yes, as pure hydro in 3D static. Not matched: luna-cpp's 3D box is periodic (LUNA's is
  outflow) and its dt is fixed (LUNA differentiates the CFL dt). The jeans and cooling cases need gravity and cooling, which
  luna-cpp does not have.
- **eta recovery:** no. luna-cpp has no source terms, cooling or external gravity. The closest it can do is a source-free
  analogue: recovering a blast's injected energy (and the ambient density) from the final state, the brief's case (a).
- **Turbulence emergence (isothermal thermostat) and the corrector (a network inside the step):** not matched.

**What LUNA lacks of our set, added on LUNA branch `autodiff-examples`** (worktree /raven/u/uli/LUNA-worktrees/autodiff-examples):
- `sod_theta.py`: astronomix's Sod θ;
- `kh_twin.py`: astronomix's KH twin;
- the field-level inference (to come).

## Step 3, example 1: Sod θ (1D static), against astronomix and LUNA

Setup: astronomix's own [P]. [0, 1], N = 200, γ = 5/3, outflow walls, θ = (ρL, PL, uL, ρR, PR, uR) = (1, 1, 0, 0.125, 0.1, 0),
250 fixed steps of 8e-4 to t = 0.2, J = ½∫(ρ² + v² + P²) dx. Ours: MUSCL-Hancock, minmod, HLLC, FP64. LUNA: the same scheme, limiter,
dt and steps (LUNA `scripts/examples/autodiff/sod_theta.py`, added on its branch `autodiff-examples`).
- **Not matched with astronomix:** their finite-volume scheme is VL2 (two stages) with PLM; their limiter is not stated.
- **Scripts:** `src/examples/sod_theta.cpp` (driver), `scripts/examples/sod_theta.py`, `sod_theta_figures.py`, `sod_theta_a100.sh`.
- **Runs:** A100 jobs 32907427 and 32907815, and 32908436 for the noisy map. Outputs, npz included:
  /ptmp/uli/luna-cpp-adx/runs/sod_theta/.

**The gradient** [M]:
- **dJ/dθ:** = (0.30974, 0.58372, 0.49626, −0.67804, −0.22902, 0.13620).
- **Our two modes agree:** adjoint against six tangents 6.5e-16 of the largest entry.
- **LUNA's two modes agree:** grad against jacfwd 6.5e-16.
- **The two codes agree:** luna-cpp against LUNA 3.3e-16; J itself 1.2e-15.

**Against finite differences** (‖g − g_FD‖/‖g‖, astronomix's measure: the closer one-sided difference per parameter) [M]:

| h | 1e-2 | 1e-3 | 1e-4 | 1e-5 | 1e-6 | 1e-7 | 1e-8 |
|---|---|---|---|---|---|---|---|
| luna-cpp, closer one-sided | 4.8e-2 | 6.4e-3 | 6.4e-4 | 9.9e-5 | **8.0e-6** | 9.0e-7 | 1.2e-7 |
| luna-cpp, central | 2.7e-3 | 4.0e-4 | 7.8e-4 | 4.8e-6 | 1.3e-6 | 4.5e-7 | 2.6e-7 |
| LUNA (JAX), closer one-sided | the same to two digits | | | | 8.0e-6 | 9.1e-7 | 9.6e-8 |

- **astronomix publishes 5.9e-6 (FV) and 7.2e-6 (FD-WENO) at h = 1e-6** [P]. Ours is 8.0e-6.
- **The residual falls as O(h)** in all three codes, as a one-sided difference must, down to 1e-7 at h = 1e-8.
- **The central difference** reaches 1.3e-6 at h = 1e-6.

**The sensitivity map dJ/dU0** (one adjoint, 200 × 3 entries) [M]:
- **At the exactly flat Sod state:** central and one-sided differences differ from both codes' map by up to 1.8e-3 of its
  largest entry, at the momentum and energy entries of the flat cells.
  - **Why:** at a flat cell minmod's directional derivative, minmod(da, db), is not linear in the direction, so no derivative
    exists there. Both codes take the same convention (0); they differ from each other by 9.7e-6 there.
  - **This does not touch dJ/dθ:** a θ direction keeps both states flat.
- **At Sod + 1e-3 sin(2.3 i + v)(|U0| + 1)** (no cell flat):
  - the two codes' maps agree to 2.0e-14;
  - ours matches central differences (h = 1e-6) at 24 entries to 8.6e-6.
- **The end cells' entries** are 54 and 56 (momentum), against O(1) inside: the outflow wall copies them into the ghosts.

**The inverse problem** [M]. Recover all six θ from the final density field alone (L = ½∫(ρ − ρ_obs)² dx), with L-BFGS-B from 8
seeded starts (ρ, P ×exp(0.4 N), u + 0.2 N):
- **7 of 8 starts recover θ** to 1e-9 – 2e-7, in 32–40 gradients each.
- **One start ends in a local minimum** (L = 5.9e-4, |θ − θ*| = 0.44). LUNA ends in the same one.
- **The two codes' paths coincide** gradient for gradient (figure).
- **Wall time:** 12.5 s for 319 gradients (luna-cpp, the pipe included) against 9.6 s for 325 (LUNA).

**Cost per gradient at astronomix's size, N = 200, 250 steps** [M]:

| | luna-cpp | LUNA (JAX) |
|---|---|---|
| forward | 11.7 ms (with the tape) | 6.4 ms |
| gradient, one adjoint | 27.2 ms | 21.3 ms |
| six tangents | 70.3 ms | 13.2 ms |

At N = 200 both codes are bound by launches. Ours launches one kernel per step from the host; LUNA runs one compiled scan.

**Cost per step at larger N** (20 steps at the same Courant, median of 5; G cell updates/s of the forward, and each derivative
step's time over the forward's) [M]:

| N | luna-cpp forward | tangent | adjoint | LUNA forward | tangent (jvp) | gradient |
|---|---|---|---|---|---|---|
| 16 384 | 0.50 G | 1.65× | 3.49× | 0.50 G | 1.28× | 2.79× |
| 131 072 | 1.77 G | 2.90× | 5.62× | 3.10 G | 1.85× | 4.39× |
| 1 048 576 | 2.41 G | 3.39× | 6.96× | 3.37 G | 2.26× | 5.31× |
| 8 388 608 | 2.32 G | 3.25× (0.71 G) | 6.52× (0.36 G) | 3.63 G | 2.31× (1.57 G) | 5.42× (0.67 G) |

- **In 1D, LUNA's XLA step and its JAX derivatives are faster than luna-cpp's 1D kernels**: forward 1.6×, tangent 2.2×, gradient 1.9×
  at 8.4M cells.
- **Why** [I]:
  - luna-cpp's 1D derivative kernels are the correctness-first ones of L2; its adjoint recomputes the four faces around each cell.
  - luna-cpp's 1D forward is not its optimised path (the fused 3D/2D kernels are).
  - The static 2D/3D derivatives (2.1×/2.5× of a forward at 128³) are the optimised ones.
- **Known gap, not a measured limit** (owner, 2026-11-30): luna-cpp's 1D derivative kernels are the correctness-first ones, about
  2× behind LUNA's JAX derivatives. Nobody has profiled or tuned them; the 1D derivatives have not had the speed-of-light work
  the 3D step had.
- **Memory:**
  - our tape is 24 B/cell per step stored, on the device;
  - LUNA's device peak was 5656 MiB at 8.4M cells and 20 steps (707 B/cell), the tape included.
