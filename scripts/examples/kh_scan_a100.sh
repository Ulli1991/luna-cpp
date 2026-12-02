#!/bin/bash
# The KH twin's loss along one line, moving mesh, with the step's switches logged per point (scripts/examples/kh_scan.py).
#   sbatch -o <logs>/khscan-%j.log scripts/examples/kh_scan_a100.sh
#SBATCH -J kh_scan
#SBATCH -p gpu1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=01:00:00
set -uo pipefail
source /etc/profile.d/modules.sh; module purge; module load gcc/14 cuda/13.0 cmake hdf5-serial
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm --format=csv,noheader
repo=${REPO:-/raven/u/uli/luna-cpp-adx}
luna=${LUNA_REPO:-/raven/u/uli/LUNA-worktrees/autodiff-examples}
py=$HOME/jax-env/bin/python
b=${BUILD:-/ptmp/uli/luna-cpp-adx/build/cuda-c057c98}
out=/ptmp/uli/luna-cpp-adx/runs/kh_twin
work=/ptmp/uli/luna-cpp-adx/tmp/kh-${SLURM_JOB_ID:-0}
mkdir -p $out $work
cd $repo && git log --oneline -1
cmake -S . -B $b -DCMAKE_BUILD_TYPE=Release -DKokkos_DIR=/u/uli/kokkos-cuda/lib64/cmake/Kokkos \
    -DCMAKE_CXX_COMPILER=/u/uli/kokkos-src/bin/nvcc_wrapper -DLUNA_DERIVATIVE_EXAMPLES=ON \
    -DLUNA_VORONOI_SOURCE=${VORONOI_SOURCE:-$repo/extern/voronoi-cpp} > $b.cfg.log 2>&1 || { echo "configure failed"; tail -20 $b.cfg.log; exit 1; }
cmake --build $b --parallel 16 --target luna_rollout > $b.rollout.log 2>&1; echo "rollout build exit $?"
grep -E "error" -A3 $b.rollout.log | head -40
[[ -x $b/rollout ]] || exit 1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONDONTWRITEBYTECODE=1
cd $repo/scripts/examples
git -C ${VORONOI_SOURCE:-$repo/extern/voronoi-cpp} log --oneline -1
$py -u kh_scan.py $b/rollout $out/kh_scan_moving_64.npz $work --n=64
$py -u kh_scan.py $b/rollout $out/kh_scan_static_64.npz $work --n=64 --static
$py -u kh_scan.py $b/rollout $out/kh_scan_moving_128.npz $work --n=128
