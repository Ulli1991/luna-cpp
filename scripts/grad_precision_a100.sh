#!/bin/bash
# Gradient precision, double against grad32 and grad16, everything else double, default integrators (moving: two passes, static:
# one pass), on one A100; each mode one job on one node, compare within a job. From the repository root:
#   sbatch --export=ALL,BIN=<dir>,OUT=<runs> -o <logs>/grad-%j.out scripts/grad_precision_a100.sh <mode> [args]
# BIN holds hydro_sedov and hydro_wave3d. Modes:
#   wave <tag> <problem> <moving|static> <jitter> <amp> <t_end, or - for the problem's> <nx ...>   end states OUT/<tag>_<nx>_<mesh>_<prec>.npy
#   sedov <side> <moving|static> <prec ...>   to t_end, final snapshot in OUT/sedov_<side>_<mesh>_<prec>
#   speed             40 steps, --memory, the three interleaved: 128^3 3 rounds, 256^3 2 rounds, moving and static
#   contrast          the first steps per step (--watch), 256^3 as it is, 128^3 with a colder background; a uniform stream
# The clock and GPU memory go into OUT/clock-<job>.csv, one line per 2 s; `@ <epoch>` lines in the log bound each run.
#SBATCH -J gradprec
#SBATCH -p gpudev,gpu1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=00:15:00
set -uo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0 cmake hdf5-serial
mode="$1"
shift
mkdir -p "$OUT"
hostname
nvidia-smi --query-gpu=name,clocks.max.sm,clocks.applications.graphics,power.limit --format=csv,noheader
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,memory.used,power.draw --format=csv,noheader -l 2 >"$OUT/clock-${SLURM_JOB_ID:-0}.csv" &
smi=$!
trap 'kill $smi 2>/dev/null' EXIT
keep='^(mesh|run|phases|throughput|memory|conservation|fallbacks|checksum|ours3d|mesh_updates|watch|snapshot)|what'
all="default grad32 grad16"
mark() { echo "@ $(date +%s) $*"; }
flags() { [[ "$1" == moving ]] && echo --moving; }

case "$mode" in
wave)
    tag=$1 problem=$2 mesh=$3 jitter=$4 amp=$5 t_end=$6
    shift 6
    time_flag=""
    [[ "$t_end" != - ]] && time_flag="--t-end=$t_end"
    for nx in "$@"; do
        for p in $all; do
            mark "$tag $nx $mesh $p"
            "$BIN/hydro_wave3d" "$problem" "$nx" $(flags "$mesh") --jitter="$jitter" --amp="$amp" $time_flag --precision=$p \
                --out="$OUT/${tag}_${nx}_${mesh}_$p.npy" 2>&1 | grep -E "$keep"
        done
    done
    ;;
sedov)
    side=$1 mesh=$2
    shift 2
    for p in "$@"; do
        mark "sedov $side $mesh $p"
        run="$OUT/sedov_${side}_${mesh}_$p"
        rm -rf "$run"
        "$BIN/hydro_sedov" "$side" jittered $(flags "$mesh") --memory --precision=$p --snapshots=1 --out="$run" 2>&1 | grep -E "$keep"
    done
    ;;
speed)
    for round in 1 2 3; do
        for mesh in moving static; do
            for p in $all; do
                mark "speed 128 $mesh $p round $round"
                "$BIN/hydro_sedov" 128 jittered $(flags "$mesh") --steps=40 --memory --precision=$p 2>&1 | grep -E "$keep"
            done
        done
    done
    for round in 1 2; do
        for mesh in moving static; do
            for p in $all; do
                mark "speed 256 $mesh $p round $round"
                "$BIN/hydro_sedov" 256 jittered $(flags "$mesh") --steps=40 --memory --precision=$p 2>&1 | grep -E "$keep"
            done
        done
    done
    ;;
contrast)
    for mesh in moving static; do
        for p in $all; do
            mark "contrast 256 $mesh $p cold 1"
            run="$OUT/contrast_256_${mesh}_${p}_1"
            rm -rf "$run"
            "$BIN/hydro_sedov" 256 jittered $(flags "$mesh") --steps=60 --watch --precision=$p --snapshots=1 --out="$run" 2>&1 | grep -E "$keep"
        done
    done
    for cold in 1e-4 1e-8; do
        for mesh in moving static; do
            for p in $all; do
                mark "contrast 128 $mesh $p cold $cold"
                run="$OUT/contrast_128_${mesh}_${p}_$cold"
                rm -rf "$run"
                "$BIN/hydro_sedov" 128 jittered $(flags "$mesh") --steps=200 --watch --cold=$cold --precision=$p --snapshots=1 --out="$run" 2>&1 | grep -E "$keep"
            done
        done
    done
    for p in $all; do
        mark "uniform stream 128 moving $p"
        "$BIN/hydro_sedov" 128 jittered --moving --no-blast --bulk=100 --steps=20 --precision=$p 2>&1 | grep -E "$keep"
    done
    ;;
esac
