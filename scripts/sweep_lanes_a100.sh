#!/bin/bash
# Lever B (the sweep with lanes per cell, LUNA_SWEEP_LANES; the code is in luna-cpp 257cce4, removed after this measurement) against main's one-thread sweep from one binary: build the
# tree against a local voronoi-cpp (no network on compute nodes), then Sedov moving 40 steps, fenced phases, at 128^3
# (3 rounds) and 256^3 (2 rounds), variants alternating; checksums for the bits run to run.
#   sbatch --export=ALL,TREE=<luna-cpp tree>,VORONOI=<voronoi-cpp checkout>,BUILD=<build dir> -o <logs>/lanes-%j.out scripts/sweep_lanes_a100.sh
#SBATCH -J sweep_lanes
#SBATCH -p gpu1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=01:00:00
set -uo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0 cmake hdf5-serial
git -C "$TREE" log --oneline -1 | cut -c1-80
git -C "$VORONOI" log --oneline -1 | cut -c1-80
if [[ ! -f "$BUILD/CMakeCache.txt" ]]; then
    cmake -S "$TREE" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/u/uli/kokkos-src/bin/nvcc_wrapper \
        -DKokkos_DIR=/u/uli/kokkos-cuda/lib64/cmake/Kokkos -DCMAKE_CXX_FLAGS=-lineinfo -DLUNA_VORONOI_SOURCE="$VORONOI" \
        -DBUILD_TESTING=OFF > "$BUILD.cfg.log" 2>&1
fi
cmake --build "$BUILD" --parallel 18 --target luna_hydro_sedov > "$BUILD.build.log" 2>&1
echo "build exit $?"; grep -E " error" "$BUILD.build.log" | head -5
nvidia-smi --query-gpu=name,clocks.sm,clocks.applications.graphics --format=csv,noheader
for side in 128 256; do
    rounds="1 2 3"; [[ $side == 256 ]] && rounds="1 2"
    for r in $rounds; do
        for lanes in 0 2 4 8; do
            echo "== lanes=$lanes ${side}^3 round $r"
            LUNA_SWEEP_LANES=$lanes "$BUILD/hydro_sedov" $side jittered --moving --steps=40 --phases | grep -E "^(phases_ms_median|checksum)"
        done
    done
done
