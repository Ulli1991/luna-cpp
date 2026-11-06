#!/bin/bash
# Below kernel level: what the hydro kernels wait for (research_notes/profile_2026-11-06.md). Each mode is one job on one GPU.
#   sbatch --export=ALL,BIN=<build with -g -lineinfo>,EXP=<scratch build>,REUSE=<scratch -DROOF_REUSE>,SIGMA=<scratch -DROOF_SIGMA>,OUT=<runs> -o <logs>/prof-%j.out \
#       scripts/profile_a100.sh <mode> [args]
# Modes:
#   hw <side> <static|two>      ncu, hardware and SASS counters per hydro kernel: stalls, hit rates, instruction mix, occupancy
#   source <side> <static|two>  ncu SourceCounters report with source imported, then the source page as CSV
#   locality <side> <steps> <list>   scratch: order of cells and faces at the steps in list, moving, two passes
#   exp <side>                  scratch experiments, each alone, in one job
#   mesh <hydro|bench> <side> <hw|source|repair> [skip count]
#                               the mesh kernels: in a two-pass Sedov run (hydro) or in voronoi_bench step, smooth flow, 0.1 spacings (bench)
#   vlocality <side> <steps> <list>   scratch voronoi_bench: order of cells and faces on the smooth flow
#   drift <side>                scratch: bulk flow, 40 and 500 steps, with and without faces sorted by owner
#   nsys <hydro|bench> <side>   trace: launches, fences, copies per step
#   ladder                      precision presets 32^3 to 256^3, static and two passes, 40 steps, --memory, one job
#   presetroof <side>           roof_peak, ncu on its FP32 kernels, then ncu per preset: FP64 and FP32 flops, bytes, time per hydro kernel
# The filter FiniteVolume keeps the launches per step fixed, see scripts/roofline_a100.sh. The first line of each log has the clock.
#SBATCH -J profile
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
mode="${1:-hw}"
shift || true
mkdir -p "$OUT"
job="${SLURM_JOB_ID:-0}"
NCU=/mpcdf/soft/SLE_15/packages/x86_64/nsight_compute/2026/ncu
hostname
nvidia-smi --query-gpu=name,uuid,clocks.max.sm,clocks.current.sm,clocks.applications.graphics --format=csv,noheader
nvidia-smi --query-gpu=timestamp,clocks.sm,utilization.gpu,memory.used,power.draw --format=csv,noheader -l 1 >"$OUT/clock-$job.csv" &
smi=$!
trap 'kill $smi 2>/dev/null' EXIT
keep='^(mesh|run|phases|throughput|memory|fallbacks|checksum|mesh_updates|locality)'
args() {  # args <mesh>: the flags of hydro_sedov
    case "$1" in
    two) echo "--moving --integrator=two-pass" ;;
    *) echo "" ;;
    esac
}
window() {  # window <mesh>: launches of FiniteVolume kernels to skip, and two steps of them
    case "$1" in
    two) echo "60 20" ;;
    *) echo "30 12" ;;
    esac
}
STALLS=""
for s in long_scoreboard short_scoreboard math_pipe_throttle lg_throttle mio_throttle tex_throttle branch_resolving no_instruction imc_miss \
    barrier wait sleeping not_selected selected dispatch_stall drain misc membar; do
    STALLS+=",smsp__warp_issue_stalled_${s}_per_warp_active.pct"
done
OPS=""
for s in bit control conversion dadd dfma dmul fp32 fp64 integer memory misc uniform; do
    OPS+=",sm__sass_thread_inst_executed_op_${s}_pred_on.sum"
done
HW=gpu__time_duration.sum,gpc__cycles_elapsed.max,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,launch__registers_per_thread,launch__block_size,launch__grid_size
HW+=,launch__occupancy_limit_registers,launch__occupancy_limit_warps,launch__occupancy_limit_blocks,launch__occupancy_limit_shared_mem,launch__occupancy_per_register_count,launch__occupancy_per_block_size,launch__thread_count,launch__sm_count
HW+=,sm__warps_active.avg.pct_of_peak_sustained_active,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_elapsed
HW+=,smsp__thread_inst_executed_per_inst_executed.ratio,smsp__thread_inst_executed_pred_on_per_inst_executed.ratio,smsp__issue_active.avg.pct_of_peak_sustained_active
HW+=,smsp__inst_executed.sum,sm__sass_thread_inst_executed.sum,sm__sass_inst_executed.sum,sm__sass_branch_targets.sum,sm__sass_branch_targets_threads_divergent.sum
HW+=,l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct,lts__t_sector_op_read_hit_rate.pct,lts__t_sector_op_write_hit_rate.pct
HW+=,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum
HW+=,l1tex__t_bytes_pipe_lsu_mem_global_op_ld_lookup_hit.sum,l1tex__t_bytes_pipe_lsu_mem_global_op_ld_lookup_miss.sum,sm__sass_sectors_mem_global.sum
HW+="$STALLS$OPS"
REPLAY=(--target-processes all --clock-control none --print-kernel-base demangled --replay-mode application --app-replay-buffer memory)
FILTER=(--kernel-name-base demangled --kernel-name "regex:FiniteVolume")

case "$mode" in
hw)
    side="$1" mesh="$2"
    read -r skip count <<<"$(window "$mesh")"
    flags="$(args "$mesh")"
    echo "== plain $side $mesh"
    "$BIN/hydro_sedov" "$side" jittered --steps=40 $flags | grep -E "$keep"
    dcgmi profile --pause
    timeout 760 "$NCU" "${REPLAY[@]}" "${FILTER[@]}" --kill 1 --launch-skip "$skip" --launch-count "$count" --metrics "$HW" --csv --page raw \
        "$BIN/hydro_sedov" "$side" jittered --steps=40 $flags >"$OUT/hw_${side}_$mesh-$job.csv" 2>"$OUT/hw_${side}_$mesh-$job.err"
    echo "ncu exit $?"
    dcgmi profile --resume
    ;;
source)
    side="$1" mesh="$2"
    read -r skip count <<<"$(window "$mesh")"
    count=$((count / 2))
    flags="$(args "$mesh")"
    report="$OUT/source_${side}_$mesh-$job"
    dcgmi profile --pause
    timeout 760 "$NCU" "${REPLAY[@]}" "${FILTER[@]}" --kill 1 --launch-skip "$skip" --launch-count "$count" --section SourceCounters --section WarpStateStats \
        --import-source yes --source-folders "$SRC" -o "$report" -f \
        "$BIN/hydro_sedov" "$side" jittered --steps=40 $flags >"$report.out" 2>&1
    echo "ncu exit $?"
    dcgmi profile --resume
    "$NCU" --import "$report.ncu-rep" --page source --print-source cuda,sass --csv >"$report.cuda.csv" 2>"$report.err"
    "$NCU" --import "$report.ncu-rep" --page source --print-source sass --csv >"$report.sass.csv" 2>>"$report.err"
    wc -l "$report".*.csv
    ;;
locality)
    side="$1" steps="$2" list="$3"
    ROOF_LOCALITY="$list" "$EXP/hydro_sedov" "$side" jittered --moving --integrator=two-pass --steps="$steps" | grep -E "$keep"
    ;;
exp)
    side="$1"
    for round in 1 2 3; do
        [[ "$side" == 256 && "$round" != 1 ]] && continue
        for mesh in static two; do
            flags="$(args "$mesh")"
            echo "== base $side $mesh round $round"
            "$EXP/hydro_sedov" "$side" jittered --steps=40 $flags | grep -E "$keep"
            echo "== grad32 $side $mesh round $round"
            "$EXP/hydro_sedov" "$side" jittered --steps=40 --precision=grad32 $flags | grep -E "$keep"
            echo "== sort $side $mesh round $round"
            ROOF_SORT_FACES=1 "$EXP/hydro_sedov" "$side" jittered --steps=40 $flags | grep -E "$keep"
            for sigma in 256 4096; do
                echo "== sigma$sigma $side $mesh round $round"
                ROOF_SIGMA=$sigma "$SIGMA/hydro_sedov" "$side" jittered --steps=40 $flags | grep -E "$keep"
            done
            if [[ "$mesh" == two ]]; then
                echo "== reuse $side $mesh round $round"
                "$REUSE/hydro_sedov" "$side" jittered --steps=40 $flags | grep -E "$keep"
            fi
        done
    done
    ;;
ladder)
    for p in default grad32 grad16 flux32 mixed; do
        for side in ${SIDES:-32 48 64 96 128 192 256}; do
            for mesh in static two; do
                echo "== ours $side $mesh precision=$p $(date +%T)"
                "$BIN/hydro_sedov" "$side" jittered --steps=40 --memory --precision="$p" $(args "$mesh") 2>&1 | grep -E "$keep|ailed|ERROR" | cut -c1-260
            done
        done
    done
    # LUNA on the same Sedov and GPU: Pallas, MC, HLLC, FP64 and FP32, two rounds, 200 steps, median of the perf lines.
    module purge
    module load gcc/13 cuda/12
    cd /raven/u/uli/LUNA
    for round in 1 2; do
        for x64 in 1 0; do
            for side in ${SIDES:-32 48 64 96 128 192 256}; do
                echo "== luna $side x64=$x64 round $round $(date +%T)"
                "$HOME/jax-env/bin/python" -u -m scripts.validation.runs.sedov3d_run nx="$side" ORDER=1 LIMITER=1 riemann_solver=hllc enable_x64=$x64 hydro_kernel=pallas \
                    write_snapshots=0 output_dir="$OUT/luna_$job" max_steps=200 2>&1 | grep -E "perf =|Performance|Using MUSCL|rror" | cut -c1-120
            done
        done
    done
    ;;
presetroof)
    side="$1"
    "$BIN/roof_peak" fp
    "$BIN/roof_peak" stream --gb=12
    PRE=gpu__time_duration.sum,gpc__cycles_elapsed.max,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,launch__registers_per_thread
    PRE+=,sm__warps_active.avg.pct_of_peak_sustained_active,sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed
    for s in dfma dadd dmul fp64 ffma fadd fmul fp32 hfma hadd hmul fp16; do
        PRE+=",sm__sass_thread_inst_executed_op_${s}_pred_on.sum"
    done
    dcgmi profile --pause
    "$NCU" --target-processes all --clock-control none --print-kernel-base demangled --replay-mode application --app-replay-buffer memory --metrics "$PRE" --csv --page raw \
        "$BIN/roof_peak" fp >"$OUT/presetpeak-$job.csv" 2>"$OUT/presetpeak-$job.err"
    for p in default grad32 grad16 flux32 mixed; do
        for mesh in static two; do
            read -r skip count <<<"$(window "$mesh")"
            timeout 150 "$NCU" "${REPLAY[@]}" "${FILTER[@]}" --kill 1 --launch-skip "$skip" --launch-count "$count" --metrics "$PRE" --csv --page raw \
                "$BIN/hydro_sedov" "$side" jittered --steps=40 --precision="$p" $(args "$mesh") >"$OUT/pre_${side}_${mesh}_$p-$job.csv" 2>"$OUT/pre_${side}_${mesh}_$p-$job.err"
            echo "ncu $p $mesh exit $?"
        done
    done
    dcgmi profile --resume
    ;;
mesh)
    target="$1" side="$2" what="$3" skip="${4:-90}" count="${5:-36}"
    if [[ "$target" == hydro ]]; then
        cmd=("$BIN/hydro_sedov" "$side" jittered --steps=40 --moving --integrator=two-pass)
    else
        cmd=("$VBENCH/voronoi_bench" step $((side * side * side)) jittered 0.1 12)
    fi
    MESHRE='(snap_positions|exact_predicates::snap|move_screened|tet_mesh::circumcentres|number_faces|update_face_rings|tet_mesh::faces|cells_incremental|CellSortWarp|CellSumsWarp)'
    tag="mesh_${target}_${side}_$what-$job"
    # voronoi_bench: the launches of the start kernels and repair differ between relaunches.
    replay=("${REPLAY[@]}"); [[ "$target" == bench ]] && replay=(--target-processes all --clock-control none --print-kernel-base demangled --replay-mode application --app-replay-mode relaxed --app-replay-match name)
    echo "== plain ${cmd[*]}"
    KOKKOS_TOOLS_LIBS= "${cmd[@]}" | grep -E "$keep|^gpuflips: step=(5|6|7)" | cut -c1-240
    dcgmi profile --pause
    case "$what" in
    hw)
        timeout 700 "$NCU" "${replay[@]}" --kernel-name-base demangled --kernel-name "regex:$MESHRE" --kill 1 --launch-skip "$skip" --launch-count "$count" --metrics "$HW" \
            --csv --page raw "${cmd[@]}" >"$OUT/$tag.csv" 2>"$OUT/$tag.err"
        ;;
    repair)
        # All passes on one launch: the number of launches of the repair changes from run to run.
        timeout 700 "$NCU" --target-processes all --clock-control none --print-kernel-base demangled --kernel-name-base demangled --kernel-name "regex:tet_repair::repair" \
            --kill 1 --launch-skip "$skip" --launch-count "$count" --metrics "$HW" --csv --page raw "${cmd[@]}" >"$OUT/$tag.csv" 2>"$OUT/$tag.err"
        ;;
    source)
        timeout 700 "$NCU" "${replay[@]}" --kernel-name-base demangled --kernel-name "regex:$MESHRE" --kill 1 --launch-skip "$skip" --launch-count "$count" \
            --section SourceCounters --section WarpStateStats --import-source yes --source-folders "$SRC" -o "$OUT/$tag" -f "${cmd[@]}" >"$OUT/$tag.out" 2>&1
        ;;
    esac
    echo "ncu exit $?"
    dcgmi profile --resume
    if [[ "$what" == source ]]; then
        "$NCU" --import "$OUT/$tag.ncu-rep" --page source --print-source cuda,sass --csv >"$OUT/$tag.cuda.csv" 2>/dev/null
        "$NCU" --import "$OUT/$tag.ncu-rep" --page source --print-source sass --csv >"$OUT/$tag.sass.csv" 2>/dev/null
    fi
    ;;
vlocality)
    side="$1" steps="$2" list="$3"
    ROOF_LOCALITY="$list" "$VBENCHX/voronoi_bench" step $((side * side * side)) jittered 0.1 "$steps" | grep -E "^locality|^# backend|^gpuflips: step=(10|50|100|200|300|400|500) "
    ;;
drift)
    # Every cell moves (a blast carried by the box): what the order loses over 500 steps, and what faces sorted by owner give back then. Scratch build.
    side="$1"
    for steps in 40 500; do
        echo "== base $side two bulk steps=$steps"
        ROOF_LOCALITY=0,$((steps - 1)) "$EXP/hydro_sedov" "$side" jittered --moving --integrator=two-pass --bulk=500 --steps=$steps | grep -E "$keep"
        echo "== sort $side two bulk steps=$steps"
        ROOF_SORT_FACES=1 "$EXP/hydro_sedov" "$side" jittered --moving --integrator=two-pass --bulk=500 --steps=$steps | grep -E "$keep"
    done
    ;;
nsys)
    target="$1" side="$2"
    module load nsight_systems/2026
    if [[ "$target" == hydro ]]; then
        cmd=("$BIN/hydro_sedov" "$side" jittered --steps=40 --moving --integrator=two-pass)
    else
        cmd=("$VBENCH/voronoi_bench" step $((side * side * side)) jittered 0.1 12)
    fi
    tag="nsys_${target}_$side-$job"
    nsys profile -t cuda --cuda-memory-usage=false -s none --cpuctxsw=none -o "$OUT/$tag" --force-overwrite true "${cmd[@]}" | grep -E "$keep"
    nsys export --type sqlite -o "$OUT/$tag.sqlite" --force-overwrite true "$OUT/$tag.nsys-rep" >/dev/null 2>&1
    ls -la "$OUT/$tag"*
    ;;
esac
