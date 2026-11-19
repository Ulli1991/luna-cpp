#!/bin/bash
# The fused flux and update (--update=fused) against the stored rows (--update=face) on one A100, from one binary
# (research_notes/fused_step_2026-11-19.md). Modes:
#   bits   Sedov 128^3 50 steps moving and static (checksum lines), the 3D vortex and sound waves (npy hashes, L1),
#          bucket statistics (LUNA_FUSED_STATS)
#   speed  Sedov <side>^3, 40 steps, fenced phases (--phases), ROUNDS rounds, the variants alternating
#   tend   Sedov <side>^3 moving to 1e4 yr: steps, GPU s, field L1, checksum, memory
#   mesh   Sedov <side>^3 moving to 1e4 yr with --phases, for each tree in TREES (mesh speed of two voronoi-cpp pins)
#   sbatch --export=ALL,BIN=<build dir>,OUT=<dir>[,VARIANTS="face fused ..."] -o <logs>/fs-%j.out scripts/fused_step_a100.sh <mode> [side]
# A variant is face, fused, or fused:ENV=VALUE+ENV=VALUE (for example fused:LUNA_FUSED_SHIFT=9).
#SBATCH -J fused_step
#SBATCH -p gpudev
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=00:15:00
set -uo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0 cmake hdf5-serial
mode="${1:-bits}" side="${2:-128}"
here="${HERE:-$(cd "$(dirname "$0")" && pwd)}"
py="${PY:-$HOME/jax-env/bin/python}"
export PYTHONPATH="${LUNA_DIR:-/raven/u/uli/LUNA}/src"
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,clocks.sm,clocks.applications.graphics --format=csv,noheader
# run_variant <variant> <command...>: the command with --update and the variant's environment.
run_variant() {
    local v="$1"
    shift
    local update="${v%%:*}" envs=""
    [[ "$v" == *:* ]] && envs="$(echo "${v#*:}" | tr '+' ' ')"
    env $envs "$@" --update="$update"
}
case "$mode" in
bits)
    for v in ${VARIANTS:-face fused}; do
        tag="$(echo "$v" | tr ':=+' '___')"
        for m in --moving ""; do
            t=${m:-static}; t=${t#--}
            echo "== $v sedov 128 $t 50 steps"
            LUNA_FUSED_STATS=1 run_variant "$v" "$BIN/hydro_sedov" 128 jittered $m --steps=50 | grep -E "^(checksum|fused_buckets|fallbacks)"
        done
        for amp in 1e-3 1e-6; do
            run_variant "$v" "$BIN/hydro_wave3d" sound 64 --moving --amp=$amp --out="$OUT/sound${amp}_$tag.npy" | grep "^ours3d" | sed "s/^/$v amp=$amp /"
            "$py" "$here/sound3d_l1.py" "$OUT/sound${amp}_$tag.npy" $amp | sed "s/^/$v amp=$amp /"
        done
        run_variant "$v" "$BIN/hydro_wave3d" vortex 64 --moving --out="$OUT/vortex_$tag.npy" | grep "^ours3d" | sed "s/^/$v /"
        "$py" "$here/norm3d.py" vortex "$OUT/vortex_$tag.npy" 64 | tail -2 | sed "s/^/vortex $v: /"
    done
    for f in "$OUT"/*.npy; do echo "npy $(basename "$f") $(sha256sum < "$f" | cut -c1-16)"; done
    ;;
speed)
    for round in ${ROUNDS:-1 2 3}; do
        for v in ${VARIANTS:-face fused}; do
            echo "== $v ${side}^3 moving round $round"
            run_variant "$v" "$BIN/hydro_sedov" "$side" jittered --moving --steps=40 --phases --memory | grep -E "^(run|phases_ms_median|memory: phase=steps|checksum)"
        done
    done
    ;;
tend)
    for v in ${VARIANTS:-face fused}; do
        tag="$(echo "$v" | tr ':=+' '___')"
        echo "== $v ${side}^3 moving to t_end"
        run_variant "$v" "$BIN/hydro_sedov" "$side" jittered --moving --snapshots=1 --memory --out="$OUT/tend${side}_$tag" |
            grep -E "^(run|fallbacks|checksum|memory: phase=steps)"
        "$py" "$here/sedov_field_l1.py" "$OUT/tend${side}_$tag" | sed "s/^/$v /"
    done
    ;;
mesh)
    for tree in $TREES; do
        echo "== $tree ${side}^3 moving to t_end, phases"
        "$tree/build-cuda/hydro_sedov" "$side" jittered --moving --snapshots=1 --phases --every=0 | grep -E "^(run|phases_ms_median|checksum)"
    done
    ;;
esac
