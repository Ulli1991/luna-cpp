#!/bin/bash
# Nsight Compute of the moving flux passes, stored rows (--update=face) against fused (--update=fused), Sedov 128^3
# jittered moving, 14 steps; 10 matching launches from launch 40 on (about step 10). Time, registers, warps, DRAM bytes,
# L2 hit rate, local memory per kernel (research_notes/fused_step_2026-11-19.md).
#   sbatch --export=ALL,BIN=<build dir>,OUT=<dir> -o <logs>/fs_ncu-%j.out scripts/fused_ncu_a100.sh [variant ...]
# A variant is face, fused, or fused:ENV=VALUE+ENV=VALUE.
#SBATCH -J fused_ncu
#SBATCH -p gpudev
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=00:15:00
set -uo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0 cmake hdf5-serial nsight_compute/2026
nvidia-smi --query-gpu=name,clocks.sm,clocks.applications.graphics --format=csv,noheader
mkdir -p "$OUT"
ncu=${NCU:-/mpcdf/soft/SLE_15/packages/x86_64/nsight_compute/2026/ncu}
metrics=gpu__time_duration.sum,launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active
metrics+=,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,lts__t_bytes.sum
metrics+=,l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum
metrics+=,smsp__average_warp_latency_issue_stalled_long_scoreboard.ratio,smsp__average_warp_latency_issue_stalled_barrier.ratio
dcgmi profile --pause 2>/dev/null
trap 'dcgmi profile --resume 2>/dev/null' EXIT
for v in ${@:-face fused}; do
    update="${v%%:*}" envs=""
    [[ "$v" == *:* ]] && envs="$(echo "${v#*:}" | tr '+' ' ')"
    tag="$(echo "$v" | tr ':=+' '___')"
    env $envs "$ncu" --target-processes all --clock-control none --kernel-name-base demangled \
        --kernel-name "regex:MovingFlux|build_buckets" --launch-skip 40 --launch-count 10 --metrics $metrics --csv --print-units base \
        "$BIN/hydro_sedov" 128 jittered --moving --steps=14 --update="$update" > "$OUT/ncu_$tag.csv" 2> "$OUT/ncu_$tag.err"
    echo "== $v: $(grep -c '"' "$OUT/ncu_$tag.csv") csv lines"
done
