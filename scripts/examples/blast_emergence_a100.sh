#!/bin/bash
# LUNA's blast-emergence example on one A100: luna-cpp static and moving (scripts/examples/blast_emergence.py on the rollout binary),
# then LUNA's own example unchanged (LUNA scripts/examples/autodiff/blast_emergence_run.py) at the same size.
#   sbatch -o <logs>/blast-%j.log scripts/examples/blast_emergence_a100.sh [n] [steps] [iters]
#SBATCH -J blast_emerge
#SBATCH -p gpu1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=03:00:00
set -uo pipefail
source /etc/profile.d/modules.sh; module purge; module load gcc/14 cuda/13.0 cmake hdf5-serial
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm --format=csv,noheader
n=${1:-256}; steps=${2:-300}; iters=${3:-200}
repo=${REPO:-/raven/u/uli/luna-cpp-adx}
luna=${LUNA_REPO:-/raven/u/uli/LUNA-worktrees/autodiff-examples}
py=$HOME/jax-env/bin/python
b=${BUILD:-/ptmp/uli/luna-cpp-adx/build/cuda-main}
out=/ptmp/uli/luna-cpp-adx/runs/blast_emergence
work=/ptmp/uli/luna-cpp-adx/tmp/blast-${SLURM_JOB_ID:-0}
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
for mode in ${MODES:-static moving}; do
    flag=$([[ $mode == moving ]] && echo --moving || true)
    $py -u blast_emergence.py $b/rollout $out/blast_emergence_cpp_${mode}_$n.npz $work $flag --n=$n --steps=$steps --iters=$iters
done
cd $work && git -C $luna log --oneline -1
[[ ${SKIP_LUNA:-0} == 1 ]] || PYTHONPATH=$luna:$luna/src XLA_PYTHON_CLIENT_PREALLOCATE=false $py -u -m scripts.examples.autodiff.blast_emergence_run \
    nx=$n n_steps=$steps n_iter=$iters movie=$out/luna_frames_$n movie_every=10 movie_nframe=5
