#!/bin/bash
# The head-to-head of phase 1 and of every lever (research_notes/luna-cpp/research_notes/fixed_grid_2026-11-19.md, section 9): luna-cpp's CUDA and Kokkos kernels
# of one or more builds and LUNA's production step on LUNA's Sedov 3D, in one job on one A100, in alternating rounds, node and clock logged.
#   sbatch --export=ALL,BINS="<name>=<dir with hydro_sedov> ...",EXACT=<dir: a LUNA_BIT_EXACT hydro_sedov>,OUT=<dir on /ptmp>[,NCU=1] \
#          -o <logs>/compare-%j.out scripts/grid_compare_a100.sh
# Matched in every row: the problem and its initial bits (--ic from LUNA's own state), N, limiter (LIMITER 0 minmod, 1 MC), HLLC, FP64, no
# floors, BOUNDARY 1, CFL 0.8, 100 steps each with its own CFL dt, the median step after 10 warm-up steps, the timed region (the whole step
# with its time step and one host sync, no output, no allocation), the node, GPU and job. Not matched: the kernels themselves (the point).
# Agreement: the 128^3 end states (and the first timed resolution >128) of every build and kernel against LUNA's (per-variable rtol=1e-10),
# the bit-exact build against LUNA (raw bits, --rtol=0).
# NCU=1: ncu on every build's kernels at 256^3 (time, DRAM, local memory, registers, occupancy, FP64 pipe, instructions, stalls).
#SBATCH -J grid_compare
#SBATCH -p gpu1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=01:30:00
set -euo pipefail
source /etc/profile.d/modules.sh
BINS="${BINS:?}" OUT="${OUT:?}"
SIDES="${SIDES:-128 256 384}" ROUNDS="${ROUNDS:-3}" STEPS="${STEPS:-100}" WARM="${WARM:-10}" NSTEPS="${NSTEPS:-40}" LIMITERS="${LIMITERS:-minmod mc}"
here="${SLURM_SUBMIT_DIR:-.}/scripts"
py="${LUNA_ENV:-$HOME/jax-env}/bin/python"
NCU_BIN=/mpcdf/soft/SLE_15/packages/x86_64/nsight_compute/2026/ncu
job="${SLURM_JOB_ID:-$$}"
RUN_DIR="$OUT/job-$job"
mkdir -p "$RUN_DIR"
echo "node $(hostname) job $job dir $RUN_DIR"
nvidia-smi --query-gpu=name,uuid,clocks.sm,clocks.max.sm,clocks.applications.graphics --format=csv,noheader
nvidia-smi --query-gpu=timestamp,clocks.sm,utilization.gpu,power.draw,temperature.gpu --format=csv,noheader -l 1 >"$RUN_DIR/clock-$job.csv" &
logger=$!
trap 'kill $logger 2>/dev/null || true' EXIT
# A build is name=dir or name=dir@flag+flag (hydro_sedov flags, + for a space, : for a comma: sbatch --export splits on commas),
# e.g. tile128=/path@--tile=1:2:64.
bdir() { local x=${1#*=}; echo "${x%%@*}"; }
bflags() { local x=${1#*=}; [[ $x == *@* ]] && echo "${x#*@}" | tr "+:" " ,"; }
for b in $BINS; do echo "build ${b%%=*}: $(bdir "$b") flags: $(bflags "$b")"; done
check_steps() {  # text expected_steps label
    local text="$1" exp="$2" lbl="$3"
    if [[ ! "$text" =~ (^|[[:space:]])steps=${exp}([[:space:]]|$) ]]; then
        echo "FAIL ($lbl): expected steps=$exp, got: $text" >&2
        exit 1
    fi
}
luna() {  # expected_steps N LIMITER [out=...]
    local exp="$1"; shift
    local log
    log=$(mktemp "$RUN_DIR/luna.XXXXXX.log")
    (module purge; module load gcc/13 cuda/12
     cd "$RUN_DIR" && PYTHONDONTWRITEBYTECODE=1 "$py" -u "$here/luna_grid_time.py" "$1" "$2" steps="$exp" warm="$WARM" "${@:3}") >"$log" 2>&1 || { cat "$log" >&2; exit 1; }
    local out
    out=$(grep -E "^luna_" "$log")
    rm -f "$log"
    check_steps "$out" "$exp" "LUNA $*"
    echo "$out"
}
ours() {  # expected_steps binary kernel N limiter ic [extra]
    local exp="$1" bin="$2" kern="$3" n="$4" lim="$5" ic="$6"; shift 6
    local log out
    log=$(mktemp "$RUN_DIR/ours.XXXXXX.log")
    (module purge; module load gcc/14 cuda/13.0 hdf5-serial
     "$bin" "$n" grid --grid --kernel="$kern" --limiter="$lim" --ic="$ic" --t-end=1e30 --steps="$exp" --warm="$WARM" "$@") >"$log" 2>&1 || { cat "$log" >&2; exit 1; }
    out=$(grep -E "^(run|checksum):" "$log" | tr '\n' ' ')
    rm -f "$log"
    check_steps "$out" "$exp" "$bin $kern $n $lim"
    echo "$out"
}
compare() {
    (module purge; module load gcc/13; "$py" "$here/grid_compare.py" "$@")
}

first_large_side=""
for s in $SIDES; do
    if [[ "$s" != "128" ]]; then first_large_side="$s"; break; fi
done

for side in $SIDES; do
    for lim in $LIMITERS; do
        l=$([[ $lim == mc ]] && echo 1 || echo 0)
        do_compare=0
        [[ "$side" == "128" || "$side" == "$first_large_side" ]] && do_compare=1
        luna_out="$RUN_DIR/luna_${side}_${lim}-${job}.npy"
        save=()
        [[ $do_compare == 1 ]] && { rm -f "$luna_out"; save=(out="$luna_out"); }
        first=$(luna "$STEPS" "$side" "$l" "${save[@]}")
        ic=$(echo "$first" | sed -n 's/^luna_ic: rho=\([^ ]*\) p_bg=[^ ]* E_bg=\([^ ]*\) E_blast=\([^ ]*\).*/\1,\2,\3/p')
        [[ -n "$ic" ]] || { echo "FAIL: missing luna_ic line for ${side}^3 $lim" >&2; exit 1; }
        echo "== ${side}^3 $lim ic=$ic"
        echo "round 1 $(echo "$first" | grep '^luna_run:')"
        for round in $(seq 1 "$ROUNDS"); do
            for b in $BINS; do
                for kernel in cuda kokkos; do
                    extra=()
                    if [[ -n "$(bflags "$b")" ]]; then read -r -a extra <<< "$(bflags "$b")"; fi
                    b_out="$RUN_DIR/${b%%=*}_${kernel}_${side}_${lim}-${job}.npy"
                    [[ $do_compare == 1 && $round == 1 ]] && { rm -f "$b_out"; extra+=(--out="$b_out"); }
                    o_line=$(ours "$STEPS" "$(bdir "$b")/hydro_sedov" "$kernel" "$side" "$lim" "$ic" "${extra[@]}")
                    echo "round $round ${b%%=*} $kernel: $o_line"
                done
            done
            if [[ $round -gt 1 ]]; then
                l_more=$(luna "$STEPS" "$side" "$l")
                echo "round $round $(echo "$l_more" | grep '^luna_run:')"
            fi
        done
        if [[ $do_compare == 1 ]]; then
            [[ -s "$luna_out" ]] || { echo "FAIL: missing LUNA state $luna_out" >&2; exit 1; }
            if [[ "$side" == "128" && -n "${EXACT:-}" ]]; then
                for kernel in cuda kokkos; do
                    ex_out="$RUN_DIR/exact_${kernel}_${side}_${lim}-${job}.npy"
                    rm -f "$ex_out"
                    ex_line=$(ours "$STEPS" "$EXACT/hydro_sedov" "$kernel" "$side" "$lim" "$ic" --out="$ex_out")
                    echo "exact $kernel: $ex_line"
                    [[ -s "$ex_out" ]] || { echo "FAIL: missing exact state $ex_out" >&2; exit 1; }
                    compare --rtol=0 "$ex_out" "$luna_out" "exact $kernel vs LUNA $lim ${side}^3"
                done
            fi
            for b in $BINS; do
                for kernel in cuda kokkos; do
                    b_out="$RUN_DIR/${b%%=*}_${kernel}_${side}_${lim}-${job}.npy"
                    [[ -s "$b_out" ]] || { echo "FAIL: missing state $b_out" >&2; exit 1; }
                    compare --rtol=1e-10 "$b_out" "$luna_out" "${b%%=*} $kernel vs LUNA $lim ${side}^3"
                done
                compare --rtol=1e-11 "$RUN_DIR/${b%%=*}_cuda_${side}_${lim}-${job}.npy" "$RUN_DIR/${b%%=*}_kokkos_${side}_${lim}-${job}.npy" "${b%%=*} cuda vs kokkos $lim ${side}^3"
            done
        fi
    done
done
# NSYS_SIDES="256 ...": post-warmup kernel times per step via cudaProfilerApi capture over NSTEPS complete steps (total steps = NSTEPS + WARM).
if [[ -n "${NSYS_SIDES:-}" ]]; then
    prof_total=$((NSTEPS + WARM))
    for side in $NSYS_SIDES; do
        for lim in ${NSYS_LIMITERS:-minmod}; do
            l=$([[ $lim == mc ]] && echo 1 || echo 0)
            base="$RUN_DIR/nsys_luna_${side}_${lim}-${job}"
            (module purge; module load gcc/13 cuda/12 nsight_systems/2026
             cd "$RUN_DIR" && PYTHONDONTWRITEBYTECODE=1 nsys profile -t cuda --capture-range=cudaProfilerApi --capture-range-end=stop \
                --cuda-graph-trace=node -o "$base" -f true "$py" -u "$here/luna_grid_time.py" "$side" "$l" steps="$prof_total" warm="$WARM" cuda_profile=1 \
                >"$base.log" 2>&1
             nsys stats -r cuda_gpu_kern_sum -f csv -o "$base" "$base.nsys-rep" >/dev/null 2>&1) || { cat "$base.log" >&2; exit 1; }
            ic=$(sed -n 's/^luna_ic: rho=\([^ ]*\) p_bg=[^ ]* E_bg=\([^ ]*\) E_blast=\([^ ]*\).*/\1,\2,\3/p' "$base.log")
            [[ -n "$ic" ]] || { echo "FAIL: missing luna_ic in $base.log" >&2; exit 1; }
            echo "nsys LUNA ${side}^3 $lim: $(grep '^luna_run:' "$base.log")"
            (module purge; module load gcc/13; "$py" "$here/nsys_kernel_sum.py" "--log=$base.log" "${base}_cuda_gpu_kern_sum.csv" "$NSTEPS" $((side * side * side)) "LUNA ${side}^3 $lim")
            for b in $BINS; do
                for kernel in cuda kokkos; do
                    base="$RUN_DIR/nsys_${b%%=*}_${kernel}_${side}_${lim}-${job}"
                    extra=()
                    if [[ -n "$(bflags "$b")" ]]; then read -r -a extra <<< "$(bflags "$b")"; fi
                    (module purge; module load gcc/14 cuda/13.0 hdf5-serial nsight_systems/2026
                     nsys profile -t cuda --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -o "$base" -f true \
                        "$(bdir "$b")/hydro_sedov" "$side" grid --grid --kernel="$kernel" --limiter="$lim" --ic="$ic" --t-end=1e30 \
                        --steps="$prof_total" --warm="$WARM" --cuda-profile "${extra[@]}" >"$base.log" 2>&1
                     nsys stats -r cuda_gpu_kern_sum -f csv -o "$base" "$base.nsys-rep" >/dev/null 2>&1) || { cat "$base.log" >&2; exit 1; }
                    (module purge; module load gcc/13; "$py" "$here/nsys_kernel_sum.py" "--log=$base.log" "${base}_cuda_gpu_kern_sum.csv" "$NSTEPS" $((side * side * side)) \
                        "${b%%=*} $kernel ${side}^3 $lim")
                done
            done
        done
    done
fi
if [[ -n "${NCU:-}" ]]; then
    M=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,launch__registers_per_thread,launch__block_size,launch__grid_size
    M+=,sm__warps_active.avg.pct_of_peak_sustained_active,sm__maximum_warps_per_active_cycle_pct,dram__throughput.avg.pct_of_peak_sustained_elapsed
    M+=,lts__t_bytes.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum
    M+=,sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active,smsp__inst_executed.sum
    M+=,smsp__sass_thread_inst_executed_op_dfma_pred_on.sum,smsp__sass_thread_inst_executed_op_dadd_pred_on.sum,smsp__sass_thread_inst_executed_op_dmul_pred_on.sum
    M+=,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct
    M+=,smsp__warp_issue_stalled_wait_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,sm__cycles_elapsed.avg.per_second
    M+=,smsp__sass_branch_targets_threads_divergent.sum,smsp__sass_inst_executed_op_branch.sum,smsp__warp_issue_stalled_branch_resolving_per_warp_active.pct
    M+=,smsp__issue_active.avg.pct_of_peak_sustained_active
    dcgmi profile --pause 2>&1 | tail -1 || true
    for b in $BINS; do
        for kernel in cuda kokkos; do
            extra=()
            if [[ -n "$(bflags "$b")" ]]; then read -r -a extra <<< "$(bflags "$b")"; fi
            (module purge; module load gcc/14 cuda/13.0 hdf5-serial
             timeout 900 "$NCU_BIN" --target-processes all --clock-control none --kernel-name-base demangled \
                --kernel-name "regex:step_kernel|faces_kernel_1x2x64|faces_kernel_128x4|predictor_kernel|StepTeam|ParallelFor" \
                --launch-skip 4 --launch-count 6 --metrics "$M" --csv --page raw "$(bdir "$b")/hydro_sedov" 256 grid --grid --kernel="$kernel" --limiter=minmod --t-end=1e30 "${extra[@]}" \
                --steps=5 >"$RUN_DIR/ncu_${b%%=*}_${kernel}-${job}.csv" 2>"$RUN_DIR/ncu_${b%%=*}_${kernel}-${job}.err")
        done
    done
    dcgmi profile --resume 2>&1 | tail -1 || true
    (module purge; module load gcc/13; "$py" "$here/ncu_table.py" 16777216 "$RUN_DIR"/ncu_*-"$job".csv)
fi
