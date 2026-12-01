#!/bin/bash
# The fixed-grid merge on one A100: main's default path unchanged (scripts/voronoi_bits_a100.sh with OLD = main's tree and NEW = the
# merge's: builds, A100 ctest of NEW, bits on the standard set), and grid_test's LUNA cases bit for bit in a LUNA_BIT_EXACT build.
#   sbatch --export=ALL,OLDTREE=<main tree>,NEWTREE=<merge tree>,VORONOI=<voronoi-cpp checkout>,COMMIT=<its sha>,OUT=<dir> \
#          -o <logs>/merge_proof-%j.out scripts/grid_merge_proof_a100.sh
#SBATCH -J grid_merge_proof
#SBATCH -p gpu1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=02:00:00
set -uo pipefail
source /etc/profile.d/modules.sh; module purge; module load gcc/14 cuda/13.0 cmake hdf5-serial
old="${OLDTREE:?}" new="${NEWTREE:?}" out="${OUT:?}"
src="-DLUNA_VORONOI_SOURCE=${VORONOI:?} -DLUNA_VORONOI_COMMIT=${COMMIT:?}"
cfg="-DCMAKE_BUILD_TYPE=Release -DKokkos_DIR=/u/uli/kokkos-cuda/lib64/cmake/Kokkos -DCMAKE_CXX_COMPILER=/u/uli/kokkos-src/bin/nvcc_wrapper"
mkdir -p "$out"
hostname
for t in old new; do
    tree=${!t}
    echo "$t $(git -C $tree log --oneline -1 | cut -c1-80)"
    cmake -S $tree -B $tree/build-proof-cuda $cfg $src > $out/$t.cfg.log 2>&1; echo "configure $t exit $?"
done
cmake -S $new -B $new/build-proof-exact $cfg $src -DLUNA_BIT_EXACT=ON > $out/exact.cfg.log 2>&1; echo "configure exact exit $?"
OLD=$old/build-proof-cuda NEW=$new/build-proof-cuda OUT=$out bash $new/scripts/voronoi_bits_a100.sh
cmake --build $new/build-proof-exact --parallel 18 --target grid_test > $out/exact.build.log 2>&1; echo "build exact exit $?"
echo "== grid_test, default build (FMA)"
$new/build-proof-cuda/grid_test | grep -E "FAIL|forms|cases|^build"
echo "== grid_test, bit-exact build"
$new/build-proof-exact/grid_test | grep -E "FAIL|forms|cases|^build"
$new/build-proof-exact/grid_test | grep -c "  ok    LUNA .*bits"
echo "== grid_test, bit-exact build, luna-reference-solutions' larger cases"
$new/build-proof-exact/grid_test /ptmp/uli/luna-cpp-fixed-grid/luna_refs/grid_bits | grep -E "FAIL|LUNA|cases"
