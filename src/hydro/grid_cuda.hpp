#pragma once

// The fixed-grid step as hand-written CUDA kernels (research_notes/luna-cpp/research_notes/fixed_grid_2026-11-19.md): the per-cell numerics are grid.hpp's
// cell_step() and predictor_cell(), the same functions the Kokkos kernels call; only the launch and the block's minimum of the time step
// differ. Built only with Kokkos's CUDA backend (nvcc_wrapper compiles every source as CUDA). Used by: GridFiniteVolume::step (Kernel::cuda).
#if defined(KOKKOS_ENABLE_CUDA)

#include "grid.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <type_traits>

// Launch bounds of step_kernel for a register sweep: -DLUNA_GRID_MIN_BLOCKS=b -DLUNA_GRID_MAX_THREADS=t caps the registers so that b
// blocks of t threads fit an SM. Off by default (caps are measured both ways, research_notes/luna-cpp/research_notes/fixed_grid_2026-11-19.md).
#if defined(LUNA_GRID_MIN_BLOCKS)
#define LUNA_GRID_BOUNDS __launch_bounds__(LUNA_GRID_MAX_THREADS, LUNA_GRID_MIN_BLOCKS)
#else
#define LUNA_GRID_BOUNDS
#endif

namespace hydro::grid {

// The smaller of two time steps (a NaN cell's -inf wins). Used by: block_min().
__device__ inline double smaller(double a, double b) { return b < a ? b : a; }

// The block's minimum of x, valid in thread 0 (lever 6): a shuffle tree in each warp, the warps' minima through 32 doubles of shared
// memory, a shuffle tree again; blocks under 32 threads (powers of two) take a shared-memory tree. The same minimum as any order.
// Used by: step_kernel.
__device__ inline double block_min(double x) {
    __shared__ double low[32];
    const int t = static_cast<int>(threadIdx.x), n = static_cast<int>(blockDim.x);
    if (n < 32) {
        low[t] = x;
        __syncthreads();
        for (int w = n / 2; w > 0; w >>= 1) {
            if (t < w) low[t] = smaller(low[t], low[t + w]);
            __syncthreads();
        }
        return low[0];
    }
    for (int offset = 16; offset > 0; offset >>= 1) x = smaller(x, __shfl_down_sync(0xffffffffu, x, offset));
    if ((t & 31) == 0) low[t >> 5] = x;
    __syncthreads();
    if (t < 32) {
        x = t < n / 32 ? low[t] : Kokkos::Experimental::infinity_v<double>;
        for (int offset = 16; offset > 0; offset >>= 1) x = smaller(x, __shfl_down_sync(0xffffffffu, x, offset));
    }
    return x;
}

// One block per tile, one thread per cell (z fastest within the tile, tiles numbered z fastest as the Kokkos kernel's league), the
// tile's minimum time step by block_min(), then one atomicMin on its order key. Split: the faces pass of the split step, reading the
// half-step states H. S: the options fixed at compile time (Fixed).
template <int D, class Riemann, bool Split, class S>
__device__ inline void step_body(Field<D> W, HalfField<D> H, Arrays a, Params p, double dt, int3 tile, int3 tiles, unsigned long long* key) {
    S::apply(p, W);
    const int r = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const int tz = r % tiles.z, ty = (r / tiles.z) % tiles.y, tx = r / (tiles.z * tiles.y);
    const int k = tz * tile.z + t % tile.z, j = ty * tile.y + (t / tile.z) % tile.y, i = tx * tile.x + t / (tile.z * tile.y);
    const double cell = (i < W.n[0] && j < W.n[1] && k < W.n[2]) ? cell_step<D, Riemann, Split>(W, a, i, j, k, p, dt, H)
                                                                 : Kokkos::Experimental::infinity_v<double>;
    const double low = block_min(cell);
    if (t == 0) atomicMin(key, static_cast<unsigned long long>(order_key(low)));
}
template <int D, class Riemann, bool Split, class S = Fixed<>>
__global__ void LUNA_GRID_BOUNDS step_kernel(Field<D> W, HalfField<D> H, Arrays a, Params p, double dt, int3 tile, int3 tiles, unsigned long long* key) {
    step_body<D, Riemann, Split, S>(W, H, a, p, dt, tile, tiles, key);
}
// The specialised faces pass with registers capped for 4 blocks of <= 128 threads per SM; threads past the grid edge are masked.
// Used by: split_cuda() (Launch::bounded).
template <int D, class Riemann, class S>
__global__ void __launch_bounds__(128, 4) faces_kernel_128x4(Field<D> W, HalfField<D> H, Arrays a, Params p, double dt, int3 tile, int3 tiles,
                                                             unsigned long long* key) {
    step_body<D, Riemann, true, S>(W, H, a, p, dt, tile, tiles, key);
}

// The predictor pass of the split step: one thread per cell of the grid plus its ghost ring, numbered z fastest.
template <int D, class S = Fixed<>>
__global__ void predictor_kernel(Field<D> W, HalfField<D> H, Params p, double h) {
    S::apply(p, W);
    const long c = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= H.cells) return;
    const int k = static_cast<int>(c % H.m[2]), j = static_cast<int>((c / H.m[2]) % H.m[1]);
    const int i = static_cast<int>(c / (static_cast<long>(H.m[2]) * H.m[1]));
    predictor_any<D>(W, H, i - 1, D > 1 ? j - 1 : j, D > 2 ? k - 1 : k, p, h);
}

// 0-stack 3D-blocked predictor for large 3D grids (> 256^3): keeps W(i-1..i+1) hot in L1/L2 without register spills.
template <class S, int TX, int TY, int TZ>
__global__ void predictor_3d_blocked(Field<3> W, HalfField<3> H, Params p, double h, int3 tiles) {
    S::apply(p, W);
    const int r = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const int tz_blk = r % tiles.z, ty_blk = (r / tiles.z) % tiles.y, tx_blk = r / (tiles.z * tiles.y);
    const int lz = t % TZ, ly = (t / TZ) % TY, lx = t / (TZ * TY);
    const int qi = tx_blk * TX + lx, qj = ty_blk * TY + ly, qk = tz_blk * TZ + lz;
    if (qi >= H.m[0] || qj >= H.m[1] || qk >= H.m[2]) return;
    predictor_any<3>(W, H, qi - 1, qj - 1, qk - 1, p, h);
}

// Single face flux between cell (i,j,k) and (i+di,j+dj,k+dk) along axis d (0-ULP identical to divergence_split).
template <class Riemann>
__device__ inline State<3> single_face_3d(const Field<3>& W, const HalfField<3>& H,
                                          int i, int j, int k, int d, const Params& p) {
    const int di = (d == 0), dj = (d == 1), dk = (d == 2);
    const State<3> WLm = W(i - di, j - dj, k - dk);
    const State<3> WL  = W(i,      j,      k);
    const State<3> WR  = W(i + di, j + dj, k + dk);
    const State<3> WRp = W(i + 2 * di, j + 2 * dj, k + 2 * dk);
    State<3> sL, sR;
    LUNA_GRID_UNROLL
    for (int v = 0; v < 5; ++v) {
        sL[v] = limit(WL[v] - WLm[v], WR[v] - WL[v], p.limiter);
        sR[v] = limit(WR[v] - WL[v], WRp[v] - WR[v], p.limiter);
    }
    return face_flux<3, Riemann>(H(i, j, k), sL, WL, H(i + di, j + dj, k + dk), sR, WR, d, p);
}

// 3-flux-sharing 2.5D slab faces pass (8x32 = 256 threads, K slices along x): shares x-flux in registers, y-flux in
// bank-conflict-free double-buffered shared memory (1 barrier/slice), and z-flux via __shfl_up_sync (~3.31 HLLC/cell, 0-ULP).
template <class Riemann, class S>
__global__ void __launch_bounds__(256, 2)
faces_slab_xyz_8x32(Field<3> W, HalfField<3> H, Arrays a, Params p, double dt, int3 tiles, int K, unsigned long long* key) {
    S::apply(p, W);
    __shared__ double sy[2][8][5][32];
    __shared__ double by[2][5][32];
    __shared__ double bz[2][5][8];

    const int r = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const int tz_blk = r % tiles.z, ty_blk = (r / tiles.z) % tiles.y, tx_blk = r / (tiles.z * tiles.y);
    const int ly = t >> 5, lz = t & 31;
    const int j0 = ty_blk * 8, k0 = tz_blk * 32;
    const int j = j0 + ly, k = k0 + lz;
    const int i0 = tx_blk * K;
    const int i_end = i0 + K < W.n[0] ? i0 + K : W.n[0];
    const bool valid_yz = (j < W.n[1] && k < W.n[2]);

    double cell_low = Kokkos::Experimental::infinity_v<double>;
    State<3> Fm_x;
    if (valid_yz && i0 < W.n[0]) Fm_x = single_face_3d<Riemann>(W, H, i0 - 1, j, k, 0, p);

    for (int i = i0; i < i_end; ++i) {
        const int buf = (i - i0) & 1;
        State<3> dU, Fp_y, Fp_z;
        if (valid_yz) {
            const State<3> Fp_x = single_face_3d<Riemann>(W, H, i, j, k, 0, p);
            LUNA_GRID_UNROLL
            for (int v = 0; v < 5; ++v) dU[v] = (Fm_x[v] - Fp_x[v]) * p.inv[0];
            Fm_x = Fp_x;

            Fp_y = single_face_3d<Riemann>(W, H, i, j, k, 1, p);
            LUNA_GRID_UNROLL
            for (int v = 0; v < 5; ++v) sy[buf][ly][v][lz] = Fp_y[v];

            Fp_z = single_face_3d<Riemann>(W, H, i, j, k, 2, p);
        }

        State<3> Fm_z;
        LUNA_GRID_UNROLL
        for (int v = 0; v < 5; ++v) Fm_z[v] = __shfl_up_sync(0xffffffffu, Fp_z[v], 1);

        if (t < 32) {
            const int bk = k0 + t;
            if (j0 < W.n[1] && bk < W.n[2]) {
                const State<3> Fb = single_face_3d<Riemann>(W, H, i, j0 - 1, bk, 1, p);
                LUNA_GRID_UNROLL
                for (int v = 0; v < 5; ++v) by[buf][v][t] = Fb[v];
            }
        } else if (t < 40) {
            const int bly = t - 32;
            const int bj = j0 + bly;
            if (bj < W.n[1] && k0 < W.n[2]) {
                const State<3> Fb = single_face_3d<Riemann>(W, H, i, bj, k0 - 1, 2, p);
                LUNA_GRID_UNROLL
                for (int v = 0; v < 5; ++v) bz[buf][v][bly] = Fb[v];
            }
        }
        __syncthreads();

        if (valid_yz) {
            LUNA_GRID_UNROLL
            for (int v = 0; v < 5; ++v) {
                const double fmy = (ly > 0) ? sy[buf][ly - 1][v][lz] : by[buf][v][lz];
                dU[v] += (fmy - Fp_y[v]) * p.inv[1];
            }
            LUNA_GRID_UNROLL
            for (int v = 0; v < 5; ++v) {
                const double fmz = (lz > 0) ? Fm_z[v] : bz[buf][v][ly];
                dU[v] += (fmz - Fp_z[v]) * p.inv[2];
            }
            const long at = (static_cast<long>(i) * W.n[1] + j) * W.n[2] + k;
            State<3> U;
            LUNA_GRID_UNROLL
            for (int v = 0; v < 5; ++v) {
                U[v] = a.U[v * W.cells + at] + dt * dU[v];
                a.U_next[v * W.cells + at] = U[v];
            }
            const State<3> Wn = to_primitive<3>(U, p);
            LUNA_GRID_UNROLL
            for (int v = 0; v < 5; ++v) a.W_next[v * W.cells + at] = Wn[v];
            cell_low = smaller(cell_low, cell_dt<3>(U, p));
        }
    }

    const double low = block_min(cell_low);
    if (t == 0) atomicMin(key, static_cast<unsigned long long>(order_key(low)));
}

// One step's launch arguments. Used by: step_cuda() and its dispatch.
template <int D>
struct Launch {
    cudaStream_t stream;
    Field<D> W;
    HalfField<D> H;
    Arrays a;
    Params p;
    double dt;
    int3 tile, tiles;
    int threads, blocks;
    unsigned long long* key;
    bool bounded;      // the specialised faces pass with launch bounds (faces_kernel_128x4) where the block has at most 128 threads
    bool custom_tile;  // true when the caller explicitly requested --tile=...
};

// The split step with the options S fixed at compile time: the predictor pass, then the faces pass.
template <int D, class Riemann, class S>
void split_cuda(const Launch<D>& l) {
    if constexpr (D == 3) {
        if (l.W.cells > 256L * 256L * 256L) {
            const int3 pt = make_int3((l.H.m[0] + 3) / 4, (l.H.m[1] + 1) / 2, (l.H.m[2] + 31) / 32);
            predictor_3d_blocked<S, 4, 2, 32><<<static_cast<unsigned>(pt.x * pt.y * pt.z), 256, 0, l.stream>>>(l.W, l.H, l.p, 0.5 * l.dt, pt);
        } else {
            predictor_kernel<D, S><<<static_cast<unsigned>((l.H.cells + 255) / 256), 256, 0, l.stream>>>(l.W, l.H, l.p, 0.5 * l.dt);
        }
    } else {
        predictor_kernel<D, S><<<static_cast<unsigned>((l.H.cells + 255) / 256), 256, 0, l.stream>>>(l.W, l.H, l.p, 0.5 * l.dt);
    }
    if constexpr (D == 3 && !std::is_same_v<S, Fixed<>>) {
        static const bool no_slab = std::getenv("LUNA_GRID_NOSLAB") != nullptr;
        if (!no_slab && l.bounded && !l.custom_tile && l.W.cells >= 128L * 128L * 128L) {
            const int K = l.W.cells >= 256L * 256L * 256L ? 16 : 8;
            const int3 st = make_int3((l.W.n[0] + K - 1) / K, (l.W.n[1] + 7) / 8, (l.W.n[2] + 31) / 32);
            faces_slab_xyz_8x32<Riemann, S><<<static_cast<unsigned>(st.x * st.y * st.z), 256, 0, l.stream>>>(
                l.W, l.H, l.a, l.p, l.dt, st, K, l.key);
            return;
        }
    }
    if constexpr (!std::is_same_v<S, Fixed<>>) {
        if (l.bounded && l.threads <= 128) {
            faces_kernel_128x4<D, Riemann, S><<<l.blocks, l.threads, 0, l.stream>>>(l.W, l.H, l.a, l.p, l.dt, l.tile, l.tiles, l.key);
            return;
        }
    }
    step_kernel<D, Riemann, true, S><<<l.blocks, l.threads, 0, l.stream>>>(l.W, l.H, l.a, l.p, l.dt, l.tile, l.tiles, l.key);
}
// The dispatch over the boundary for limiter L and face guard G (lever 5; G 1, the floors, since the verification). Used by:
// step_cuda().
template <int D, class Riemann, int L, int G>
void split_cuda_boundary(const Launch<D>& l) {
    switch (l.W.boundary) {
        case Boundary::periodic:
            return split_cuda<D, Riemann, Fixed<L, 0, G>>(l);
        case Boundary::outflow:
            return split_cuda<D, Riemann, Fixed<L, 1, G>>(l);
        case Boundary::reflective:
            return split_cuda<D, Riemann, Fixed<L, 2, G>>(l);
        default:
            return split_cuda<D, Riemann, Fixed<L, 4, G>>(l);
    }
}
// The dispatch over the limiter for face guard G. Used by: step_cuda().
template <int D, class Riemann, int G>
void split_cuda_limiter(const Launch<D>& l) {
    switch (l.p.limiter) {
        case Limiter::minmod:
            return split_cuda_boundary<D, Riemann, 0, G>(l);
        case Limiter::mc:
            return split_cuda_boundary<D, Riemann, 1, G>(l);
        default:
            return split_cuda_boundary<D, Riemann, 2, G>(l);
    }
}

// Launches the step on `stream`: tile cells per block, tiles per axis; with split, first the predictor pass. specialise: the split step
// runs a kernel instantiated for the limiter, the boundary and the floors (without first-order faces; with them, the run-time kernel).
// Used by: GridFiniteVolume::step.
template <int D, class Riemann>
void step_cuda(cudaStream_t stream, const Field<D>& W, const HalfField<D>& H, bool split, bool specialise, bool bounded, const Arrays& a,
               const Params& p, double dt, const int (&tile)[3], const int (&tiles)[3], unsigned long long* key, bool custom_tile = false) {
    const Launch<D> l{stream, W, H, a, p, dt, make_int3(tile[0], tile[1], tile[2]), make_int3(tiles[0], tiles[1], tiles[2]),
                      tile[0] * tile[1] * tile[2], tiles[0] * tiles[1] * tiles[2], key, bounded, custom_tile};
    if (!split) {
        step_kernel<D, Riemann, false><<<l.blocks, l.threads, 0, stream>>>(W, H, a, p, dt, l.tile, l.tiles, key);
        return;
    }
#if defined(LUNA_GRID_NO_SPECIALISE)  // the instantiations left out, to measure their build cost
    (void)specialise;
    return split_cuda<D, Riemann, Fixed<>>(l);
#else
    if (!specialise) return split_cuda<D, Riemann, Fixed<>>(l);
    if (p.allow_first_order)
        return p.floors ? split_cuda_limiter<D, Riemann, 3>(l) : split_cuda_limiter<D, Riemann, 2>(l);
    if (p.floors) return split_cuda_limiter<D, Riemann, 1>(l);
    return split_cuda_limiter<D, Riemann, 0>(l);
#endif
}

}  // namespace hydro::grid

#endif
