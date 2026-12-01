#!/bin/bash
# The KH twin, moving mesh: which derivative the loss follows (FD scan, dw against held grid steps), 64^2 and 128^2.
#   sbatch -o <logs>/khdiag-%j.log scripts/examples/kh_diag_a100.sh
#SBATCH -J kh_diag
#SBATCH -p gpu1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=01:00:00
set -uo pipefail
source /etc/profile.d/modules.sh; module purge; module load gcc/14 cuda/13.0 cmake hdf5-serial
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm --format=csv,noheader
n=${1:-256}; starts=${2:-4}; maxiter=${3:-60}
repo=${REPO:-/raven/u/uli/luna-cpp-adx}
luna=${LUNA_REPO:-/raven/u/uli/LUNA-worktrees/autodiff-examples}
py=$HOME/jax-env/bin/python
b=${BUILD:-/ptmp/uli/luna-cpp-adx/build/cuda-main}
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
cd $repo/scripts/examples
for nn in 64 128; do
    echo "== moving $nn^2, FD scan"
    $py -u kh_twin.py $b/rollout $out/kh_fdscan_moving_$nn.npz $work --moving --n=$nn --fd-scan
done
echo "== static 64^2, FD scan (control)"
$py -u kh_twin.py $b/rollout $out/kh_fdscan_static_64.npz $work --n=64 --fd-scan
echo "== moving 64^2, the inversion with the grid steps held"
$py -u kh_twin.py $b/rollout $out/kh_twin_cpp_moving_64_held.npz $work --moving --n=64 --starts=2 --maxiter=40 --steps-fixed
echo "== moving 64^2, the inversion with dw"
$py -u kh_twin.py $b/rollout $out/kh_twin_cpp_moving_64_dw.npz $work --moving --n=64 --starts=2 --maxiter=40
