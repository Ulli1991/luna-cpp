#!/bin/bash
# 1D, 2D & 3D unified-APU roofline, throughput, memory, and derivative cost benchmark on AMD Instinct MI300A (MPCDF Viper).
# Stages the HIP/ROCm GFX942 build of luna-cpp + voronoi-cpp and measures static, 2-pass moving, 1-pass ALE, and JVP/VJP speeds
# matching the A100 suite (docs/data/scan_1gpu_33661851.csv and scripts/dims_a100.sh) for Figure 6.
#
# Usage on Viper (viper11i / viper12i):
#   sbatch -o /ptmp/$USER/luna-cpp-viper/logs/mi300a-%j.out scripts/roofline_mi300a_viper.sh
#SBATCH -J luna_mi300a
#SBATCH -p apu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=02:00:00

set -euo pipefail
source /etc/profile.d/modules.sh 2>/dev/null || true
module purge
module load gcc/13 rocm/6.2 cmake hdf5-serial

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WORK="${WORK:-/ptmp/$USER/luna-cpp-viper}"
KOKKOS_SRC="${KOKKOS_SRC:-$HOME/kokkos-src}"
KOKKOS_HIP="${KOKKOS_HIP:-$WORK/kokkos-hip-gfx942}"
BUILD="${BUILD:-$WORK/build-hip-gfx942}"
OUT="${OUT:-$WORK/runs_${SLURM_JOB_ID:-local}}"
mkdir -p "$WORK" "$OUT"

echo "=== START luna_mi300a host=$(hostname) job=${SLURM_JOB_ID:-local} $(date -Iseconds) ==="
rocm-smi --showproductname --showmeminfo vram --showclocks || true
rocminfo | grep -E "Marketing Name|gfx94" | head -10 || true

# Prefer unified APU memory allocation awareness on MI300A (128 GiB HBM3 coherent with Zen 4 cores)
export HSA_XNACK=1
export OMP_NUM_THREADS=24
export OMP_PROC_BIND=spread
export OMP_PLACES=threads

# 1. Build Kokkos with HIP + OpenMP for AMD Instinct MI300A (Kokkos_ARCH_AMD_GFX942) if not cached
if [[ ! -f "$KOKKOS_HIP/lib64/cmake/Kokkos/KokkosConfig.cmake" && ! -f "$KOKKOS_HIP/lib/cmake/Kokkos/KokkosConfig.cmake" ]]; then
    echo "=== Building Kokkos (HIP + OpenMP, ARCH_AMD_GFX942) ==="
    cmake -S "$KOKKOS_SRC" -B "$KOKKOS_HIP-build" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_COMPILER=hipcc \
        -DCMAKE_INSTALL_PREFIX="$KOKKOS_HIP" \
        -DKokkos_ENABLE_HIP=ON \
        -DKokkos_ENABLE_OPENMP=ON \
        -DKokkos_ARCH_AMD_GFX942=ON \
        -DKokkos_ARCH_ZEN4=ON
    cmake --build "$KOKKOS_HIP-build" --parallel 24
    cmake --install "$KOKKOS_HIP-build"
fi

KOKKOS_CMAKE_DIR="$KOKKOS_HIP/lib64/cmake/Kokkos"
[[ -d "$KOKKOS_CMAKE_DIR" ]] || KOKKOS_CMAKE_DIR="$KOKKOS_HIP/lib/cmake/Kokkos"

# 2. Configure & build luna-cpp (all hydro benchmarks + derivative cost suite)
echo "=== Building luna-cpp for MI300A (gfx942) ==="
cmake -S "$REPO" -B "$BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=hipcc \
    -DKokkos_DIR="$KOKKOS_CMAKE_DIR" \
    -DLUNA_DERIVATIVE_TESTS=ON \
    -DLUNA_DERIVATIVE_EXAMPLES=ON
cmake --build "$BUILD" --parallel 24

echo "=== Running CTest verification on MI300A ==="
ctest --test-dir "$BUILD" --output-on-failure

keep='^(mesh|run|phases|phase|throughput|memory|ours|checksum)|ailed'

# 3. 1D throughput scan (2^12 .. 2^24 cells)
echo "=== 1D Sedov throughput scan ==="
for e in 12 14 16 18 20 22 24; do
    n=$((1 << e))
    echo "== mi300a 1D $n static $(date +%T)"
    "$BUILD/hydro_1d" sedov "$n" --jitter=0.1 --steps=40 --repeats=1 --phases --memory 2>&1 | grep -E "$keep"
    echo "== mi300a 1D $n moving $(date +%T)"
    "$BUILD/hydro_1d" sedov "$n" --jitter=0.1 --moving --steps=40 --repeats=1 --phases --memory 2>&1 | grep -E "$keep"
done

# 4. 2D throughput scan (256^2 .. 5792^2 cells)
echo "=== 2D Sedov throughput scan ==="
for n in 256 512 1024 2048 4096 5792; do
    echo "== mi300a 2D $n static $(date +%T)"
    "$BUILD/hydro_kh2d" "$n" --problem=sedov --jitter=0.1 --steps=40 --repeats=2 --phases --memory 2>&1 | grep -E "$keep"
    echo "== mi300a 2D $n moving $(date +%T)"
    "$BUILD/hydro_kh2d" "$n" --problem=sedov --jitter=0.1 --moving --dt=arepo --courant=0.3 --steps=40 --repeats=2 --phases --memory 2>&1 | grep -E "$keep"
done

# 5. 3D throughput & HBM3 memory scan (32^3 .. 640^3: MI300A 128 GiB HBM3 fits 512^3 moving and 640^3 static!)
echo "=== 3D Sedov throughput & memory scan (grid, static, moving 2-pass, moving 1-pass ALE) ==="
CSV="$OUT/scan_1gpu_mi300a.csv"
echo "mode,precision,size,cells,steps,ms_per_step,mcell_per_s,peak_gb" > "$CSV"

for side in 32 64 128 192 256 384 512; do
    echo "== mi300a 3D $side grid FP64 $(date +%T)"
    "$BUILD/hydro_sedov" "$side" grid --precision=double --steps=25 --memory 2>&1 | tee "$OUT/3d_grid_${side}.log" | grep -E "$keep"
    echo "== mi300a 3D $side static grad16 $(date +%T)"
    "$BUILD/hydro_sedov" "$side" jittered --precision=grad16 --steps=25 --memory 2>&1 | tee "$OUT/3d_static_${side}.log" | grep -E "$keep"
    echo "== mi300a 3D $side moving1p grad16 $(date +%T)"
    "$BUILD/hydro_sedov" "$side" jittered --moving --passes=1 --precision=grad16 --steps=20 --memory 2>&1 | tee "$OUT/3d_mov1p_${side}.log" | grep -E "$keep"
    echo "== mi300a 3D $side moving2p grad16 $(date +%T)"
    "$BUILD/hydro_sedov" "$side" jittered --moving --passes=2 --precision=grad16 --steps=20 --memory 2>&1 | tee "$OUT/3d_mov2p_${side}.log" | grep -E "$keep"
done

# 6. Forward, Tangent (JVP), and Adjoint (VJP) step-cost scan on MI300A
echo "=== Derivative cost scan (3D static 64^3, 128^3 and 2D moving 512^2, 1024^2) ==="
for n in 262144 2097152; do
    "$BUILD/hydro_derivatives_test" --cost "$n"
done
for nx in 512 1024; do
    "$BUILD/hydro_derivatives_test" --cost-moving "$nx" cost
done

echo "=== DONE luna_mi300a $(date -Iseconds) ==="
