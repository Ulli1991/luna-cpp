#!/bin/bash
# Roofline of the hydro on Sedov 3D, one A100 (research_notes/roofline_2026-11-05.md). Each mode is one job on one GPU; only
# numbers of one job are compared. From the repository root:
#   sbatch --export=ALL,BIN=<cuda build>,OUT=<runs> -o <logs>/roof-%j.out scripts/roofline_a100.sh <mode> [args]
# Modes:
#   peak                   roof_peak: FP64 in registers, STREAM, pointer chase; then ncu on it (SASS per operation, DRAM bytes)
#   scale [rounds]         hydro_sedov 32^3 to 256^3 (static, one pass, two passes; 40 steps, --memory), LUNA at the same sizes
#   ncu <side> <mesh> <skip> <count>
#                          ncu of hydro_sedov, mesh = static|one|two, launches skip .. skip + count of one run, replayed by
#                          relaunching the application (256^3: 40 GB, kernel replay would save and restore it per pass)
#   launches <side ...>    the launches of an 8-step run, time only: where the steps are, for the windows of `ncu`
#   regime <side ...>      DRAM and L2 bytes of a static run by size, --cache-control none: where the hydro leaves the cache
#   luna-ncu <side> <skip> <count>
#                          ncu of LUNA, the same metrics: the kernels of the Pallas step, skip and count among them
# Every mode starts with roof_peak fp and stream (`quick`), so that each job has the roof of its own GPU.
# The clock goes into OUT/clock-<job>.csv, one line per second.
#SBATCH -J roofline
#SBATCH -p gpudev,gpu1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=00:15:00
set -uo pipefail
source /etc/profile.d/modules.sh
ours_modules() { module purge; module load gcc/14 cuda/13.0 cmake hdf5-serial; }
luna_modules() { module purge; module load gcc/13 cuda/12; }
ours_modules
mode="${1:-peak}"
shift || true
mkdir -p "$OUT"
job="${SLURM_JOB_ID:-0}"
NCU=/mpcdf/soft/SLE_15/packages/x86_64/nsight_compute/2026/ncu
LUNA=/raven/u/uli/LUNA
PY=$HOME/jax-env/bin/python
hostname
nvidia-smi --query-gpu=name,uuid,clocks.max.sm,clocks.max.mem,power.limit --format=csv,noheader
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,memory.used,power.draw --format=csv,noheader -l 1 >"$OUT/clock-$job.csv" &
smi=$!
trap 'kill $smi 2>/dev/null' EXIT
keep='^(mesh|run|phases|throughput|memory|conservation|fallbacks|checksum)'
METRICS=gpu__time_duration.sum,gpc__cycles_elapsed.max,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum
METRICS+=,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_elapsed
METRICS+=,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active
METRICS+=,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,launch__registers_per_thread
METRICS+=,sm__sass_thread_inst_executed_op_dfma_pred_on.sum,sm__sass_thread_inst_executed_op_dadd_pred_on.sum
METRICS+=,sm__sass_thread_inst_executed_op_dmul_pred_on.sum,sm__sass_thread_inst_executed_op_fp64_pred_on.sum
METRICS+=,sm__sass_sectors_mem_global.sum,lts__t_sector_op_read_hit_rate.pct
NCUFLAGS=(--target-processes all --clock-control none --print-kernel-base demangled --replay-mode application --app-replay-buffer memory)

echo "== quick roof"
"$BIN/roof_peak" fp
"$BIN/roof_peak" stream --gb=12

case "$mode" in
peak)
    echo "== chase"
    "$BIN/roof_peak" chase --chase-gb=16
    echo "== ncu of the peak kernels"
    dcgmi profile --pause
    "$NCU" "${NCUFLAGS[@]}" --metrics "$METRICS" --csv --page raw "$BIN/roof_peak" fp >"$OUT/ncu_peak_fp.csv" 2>"$OUT/ncu_peak_fp.err"
    "$NCU" "${NCUFLAGS[@]}" --metrics "$METRICS" --csv --page raw "$BIN/roof_peak" stream --gb=12 >"$OUT/ncu_peak_stream.csv" 2>"$OUT/ncu_peak_stream.err"
    dcgmi profile --resume
    ;;
scale)
    rounds="${1:-3}"
    for round in $(seq 1 "$rounds"); do
        for side in ${SIDES:-32 48 64 96 128 192 256}; do
            [[ "$side" == 256 && "$round" != 1 ]] && continue
            for flags in "" "--moving --integrator=one-pass" "--moving --integrator=two-pass"; do
                echo "== ours $side ${flags:-static} round $round $(date +%T)"
                "$BIN/hydro_sedov" "$side" jittered --steps=40 --memory $flags | grep -E "$keep"
            done
        done
    done
    luna_modules
    cd "$LUNA"
    for round in $(seq 1 "${LUNA_ROUNDS:-3}"); do
        for side in ${SIDES:-32 48 64 96 128 192 256}; do
            echo "== luna $side round $round $(date +%T)"
            "$PY" -u -m scripts.validation.runs.sedov3d_run nx="$side" ORDER=1 LIMITER=1 riemann_solver=hllc enable_x64=1 hydro_kernel=pallas \
                write_snapshots=0 output_dir="$OUT/luna_$job" max_steps=200 2>&1 | grep -E "perf =|Performance|Using MUSCL|rror"
        done
    done
    ;;
ncu)
    side="$1" mesh="$2" skip="$3" count="$4"
    flags=""
    [[ "$mesh" == one ]] && flags="--moving --integrator=one-pass"
    [[ "$mesh" == two ]] && flags="--moving --integrator=two-pass"
    echo "== plain $side $mesh"
    "$BIN/hydro_sedov" "$side" jittered --steps=40 $flags | grep -E "$keep"
    dcgmi profile --pause
    # The number of launches of the mesh repair changes from run to run (the same bits, other rounds), so a window of all
    # launches does not line up across relaunches: FILTER selects kernels launched a fixed number of times per step, and
    # the counts apply to them. REPLAY=kernel for the repair: all passes on one launch, memory saved and restored.
    name=(); [[ -n "${FILTER:-}" ]] && name=(--kernel-name-base demangled --kernel-name "regex:$FILTER")
    flagsncu=("${NCUFLAGS[@]}"); [[ "${REPLAY:-}" == kernel ]] && flagsncu=(--target-processes all --clock-control none --print-kernel-base demangled)
    tag="${side}_$mesh${TAG:-}-$job"
    timeout 700 "$NCU" "${flagsncu[@]}" "${name[@]}" --kill 1 --launch-skip "$skip" --launch-count "$count" --metrics "$METRICS" --csv --page raw \
        "$BIN/hydro_sedov" "$side" jittered --steps=40 $flags >"$OUT/ncu_$tag.csv" 2>"$OUT/ncu_$tag.err"
    echo "ncu exit $?"
    dcgmi profile --resume
    tail -2 "$OUT/ncu_$tag.err"
    wc -l "$OUT/ncu_$tag.csv"
    ;;
launches)
    # Every launch of a short run, time only: where the steps are, for the windows of `ncu`.
    dcgmi profile --pause
    for side in "$@"; do
        for mesh in static one two; do
            flags=""
            [[ "$mesh" == one ]] && flags="--moving --integrator=one-pass"
            [[ "$mesh" == two ]] && flags="--moving --integrator=two-pass"
            "$NCU" "${NCUFLAGS[@]}" --metrics gpu__time_duration.sum --csv --page raw "$BIN/hydro_sedov" "$side" jittered --steps=8 $flags \
                >"$OUT/launches_${side}_$mesh.csv" 2>/dev/null
        done
    done
    dcgmi profile --resume
    ;;
regime)
    # DRAM against L2 by size, caches left alone between kernels; all launches of an 8-step static run, hardware counters only.
    dcgmi profile --pause
    for side in "$@"; do
        "$NCU" "${NCUFLAGS[@]}" --cache-control none --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum --csv --page raw \
            "$BIN/hydro_sedov" "$side" jittered --steps=8 >"$OUT/regime_$side-$job.csv" 2>/dev/null
    done
    dcgmi profile --resume
    ;;
luna-ncu)
    side="$1" skip="$2" count="$3"
    luna_modules
    cd "$LUNA"
    args=(-u -m scripts.validation.runs.sedov3d_run nx="$side" ORDER=1 LIMITER=1 riemann_solver=hllc enable_x64=1 hydro_kernel=pallas write_snapshots=0 output_dir="$OUT/luna_$job")
    echo "== plain"
    "$PY" "${args[@]}" max_steps=40 2>&1 | grep -E "perf =|Performance|Using MUSCL|rror"
    dcgmi profile --pause
    # Without command buffers. Kernel replay did not get through a window in 12 min (jobs 31929011, 31929382), so the two
    # kernels of the Pallas step only, by relaunching.
    export XLA_FLAGS=--xla_gpu_enable_command_buffer=
    timeout 720 "$NCU" --target-processes all --clock-control none --replay-mode application --app-replay-buffer memory \
        --kernel-name 'regex:^kernel' --launch-skip "$skip" --launch-count "$count" --metrics "$METRICS" \
        --csv --page raw "$PY" "${args[@]}" max_steps=16 >"$OUT/ncu_luna_$side-$job.csv" 2>"$OUT/ncu_luna_$side-$job.err"
    echo "ncu exit $?"
    dcgmi profile --resume
    wc -l "$OUT/ncu_luna_$side-$job.csv"
    ;;
esac
