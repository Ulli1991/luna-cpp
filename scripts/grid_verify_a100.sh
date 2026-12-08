#!/bin/bash
# Like-for-like verification of the fixed grid against LUNA on one A100 node (research_notes/luna-cpp/research_notes/fixed_grid_2026-11-19.md, "Verification"):
# our FMA build and our bit-exact build (LUNA_BIT_EXACT, FMA off as LUNA's kernels) against LUNA's production Pallas step, FP64.
#   sbatch [--nodelist=<node> | --exclude=<node>] --export=ALL,FMA=<dir: hydro_sedov>,EXACT=<dir: hydro_sedov>,OUT=<dir on /ptmp> \
#          -o <logs>/verify-%j.out scripts/grid_verify_a100.sh
# Cases: Sedov minmod and MC (zero-gradient boundaries), LUNA's 3D sound wave (MC, periodic), Sedov with floors (the run-time kernels),
# Sedov with reflective boundaries; at SIDES (256 384). Every run starts from LUNA's own initial state (ic_out= / --in=), 100 steps,
# each with its own CFL dt, the median step after 10; three alternating rounds; whole steps and post-warmup nsys kernel sums (40 captured steps).
# Agreement: at 128^3 and on the first timed resolution in SIDES, each case's state after STEPS steps is checked (EXACT raw bits, FMA per-variable rtol).
#SBATCH -J grid_verify
#SBATCH -p gpudev
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=00:15:00
set -euo pipefail
source /etc/profile.d/modules.sh
FMA="${FMA:?}" EXACT="${EXACT:?}" OUT="${OUT:?}"
SIDES="${SIDES-256 384}" ROUNDS="${ROUNDS:-3}" CASES="${CASES:-sedov-minmod sedov-mc sound-mc sedov-floors sedov-reflective}"
AGREE="${AGREE-$CASES}"  # cases checked for agreement at 128^3 (empty: none); SIDES empty: agreement only
STEPS="${STEPS:-100}" WARM="${WARM:-10}" NSTEPS="${NSTEPS:-40}"  # NSTEPS = post-warmup captured steps for nsys (total steps run = NSTEPS + WARM)
here="${SLURM_SUBMIT_DIR:-.}/scripts"
py="${LUNA_ENV:-$HOME/jax-env}/bin/python"
job="${SLURM_JOB_ID:-$$}"
RUN_DIR="$OUT/job-$job"
mkdir -p "$RUN_DIR"
echo "node $(hostname) job $job dir $RUN_DIR"
nvidia-smi --query-gpu=name,uuid,clocks.sm,clocks.max.sm,clocks.applications.graphics --format=csv,noheader
nvidia-smi --query-gpu=timestamp,clocks.sm,utilization.gpu,power.draw,temperature.gpu --format=csv,noheader -l 1 >"$RUN_DIR/clock-$job.csv" &
logger=$!
trap 'kill $logger 2>/dev/null || true' EXIT
for b in FMA EXACT; do echo "build $b: $(cat "${!b}/luna_build_info.txt" 2>/dev/null || echo "${!b}")"; done

luna_args() {  # case -> LUNA's arguments
    case $1 in
    sedov-minmod) echo "0 problem=sedov" ;;
    sedov-mc) echo "1 problem=sedov" ;;
    sound-mc) echo "1 problem=sound" ;;
    sedov-floors) echo "0 problem=sedov floors=1" ;;
    sedov-reflective) echo "0 problem=sedov BOUNDARY=2" ;;
    esac
}
ours_args() {  # case -> our flags
    case $1 in
    sedov-minmod) echo "--limiter=minmod --t-end=1e30" ;;
    sedov-mc) echo "--limiter=mc --t-end=1e30" ;;
    sound-mc) echo "--limiter=mc --boundary=periodic --length=1 --gamma=1.6666666666666667 --t-end=1e30" ;;
    sedov-floors) echo "--limiter=minmod --floors --t-end=1e30" ;;
    sedov-reflective) echo "--limiter=minmod --boundary=reflective --t-end=1e30" ;;
    esac
}
check_steps() {  # line expected_steps label
    local line="$1" exp="$2" lbl="$3"
    if [[ ! "$line" =~ (^|[[:space:]])steps=${exp}([[:space:]]|$) ]]; then
        echo "FAIL ($lbl): expected steps=$exp, got: $line" >&2
        exit 1
    fi
}
luna() {  # expected_steps N args... -> prints verified luna_run line
    local exp="$1"; shift
    local log out
    log=$(mktemp "$RUN_DIR/luna.XXXXXX.log")
    (module purge; module load gcc/13 cuda/12
     cd "$RUN_DIR" && PYTHONDONTWRITEBYTECODE=1 "$py" -u "$here/luna_grid_time.py" "$@") >"$log" 2>&1 || { cat "$log" >&2; exit 1; }
    out=$(grep -E "^luna_run:" "$log" | tail -1)
    rm -f "$log"
    check_steps "$out" "$exp" "LUNA $*"
    echo "$out"
}
ensure_ic() {  # ic_file N args... -> generates once per job/problem/side and verifies non-empty
    local ic="$1"; shift
    if [[ ! -s "$ic" ]]; then
        (module purge; module load gcc/13 cuda/12
         cd "$RUN_DIR" && PYTHONDONTWRITEBYTECODE=1 "$py" -u "$here/luna_grid_time.py" "$@" ic_out="$ic" ic_only=1) || exit 1
    fi
    [[ -s "$ic" ]] || { echo "FAIL: missing initial state $ic" >&2; exit 1; }
}
ours() {  # expected_steps dir N flags... -> prints verified run line
    local exp="$1" dir="$2"; shift 2
    local log out
    log=$(mktemp "$RUN_DIR/ours.XXXXXX.log")
    (module purge; module load gcc/14 cuda/13.0 hdf5-serial
     "$dir/hydro_sedov" "$1" grid --grid --kernel=cuda "${@:2}") >"$log" 2>&1 || { cat "$log" >&2; exit 1; }
    out=$(grep -E "^run:" "$log" | tail -1)
    rm -f "$log"
    check_steps "$out" "$exp" "$dir $*"
    echo "$out"
}
ic_of() {  # case N -> job-scoped initial state file (Sedov cases at a given side share one)
    local p=sedov
    [[ $1 == sound-* ]] && p=sound
    echo "$RUN_DIR/U0_${p}_${2}-${job}.npy"
}

first_timed_side=""
for s in $SIDES; do first_timed_side="$s"; break; done

for side in $SIDES 128; do
    list=$CASES; [[ $side == 128 ]] && list=$AGREE
    for c in $list; do
        ic=$(ic_of "$c" "$side")
        read -r -a la <<< "$(luna_args "$c")"
        read -r -a oa <<< "$(ours_args "$c")"
        ensure_ic "$ic" "$side" "${la[@]}"
        if [[ $side == 128 ]]; then  # agreement only
            luna_out="$RUN_DIR/luna_${c}_128-${job}.npy"
            rm -f "$luna_out"
            l_line=$(luna 100 128 "${la[@]}" steps=100 warm=10 out="$luna_out")
            [[ -s "$luna_out" ]] || { echo "FAIL: missing LUNA 128^3 output for $c" >&2; exit 1; }
            for b in FMA EXACT; do
                b_out="$RUN_DIR/${b}_${c}_128-${job}.npy"
                rm -f "$b_out"
                o_line=$(ours 100 "${!b}" 128 "${oa[@]}" --in="$ic" --steps=100 --warm=10 --out="$b_out")
                [[ -s "$b_out" ]] || { echo "FAIL: missing $b 128^3 output for $c" >&2; exit 1; }
                tol="--rtol=0"; [[ $b == FMA ]] && tol="--rtol=1e-10"
                (module purge; module load gcc/13; "$py" "$here/grid_compare.py" "$tol" "$b_out" "$luna_out" "$b vs LUNA $c 128^3")
            done
            continue
        fi
        echo "== ${side}^3 $c"
        verify_timed=0
        [[ "$side" == "$first_timed_side" ]] && verify_timed=1
        luna_timed_out="$RUN_DIR/luna_${c}_${side}-${job}.npy"
        for round in $(seq 1 "$ROUNDS"); do
            l_extra=()
            [[ $verify_timed == 1 && $round == 1 ]] && { rm -f "$luna_timed_out"; l_extra+=(out="$luna_timed_out"); }
            l_line=$(luna "$STEPS" "$side" "${la[@]}" steps="$STEPS" warm="$WARM" "${l_extra[@]}")
            echo "round $round LUNA $l_line"
            for b in FMA EXACT; do
                o_extra=()
                b_timed_out="$RUN_DIR/${b}_${c}_${side}-${job}.npy"
                [[ $verify_timed == 1 && $round == 1 ]] && { rm -f "$b_timed_out"; o_extra+=(--out="$b_timed_out"); }
                o_line=$(ours "$STEPS" "${!b}" "$side" "${oa[@]}" --in="$ic" --steps="$STEPS" --warm="$WARM" "${o_extra[@]}")
                echo "round $round $b $o_line"
            done
        done
        if [[ $verify_timed == 1 ]]; then
            [[ -s "$luna_timed_out" ]] || { echo "FAIL: missing LUNA ${side}^3 output for $c" >&2; exit 1; }
            for b in FMA EXACT; do
                b_timed_out="$RUN_DIR/${b}_${c}_${side}-${job}.npy"
                [[ -s "$b_timed_out" ]] || { echo "FAIL: missing $b ${side}^3 output for $c" >&2; exit 1; }
                tol="--rtol=0"; [[ $b == FMA ]] && tol="--rtol=1e-10"
                (module purge; module load gcc/13; "$py" "$here/grid_compare.py" "$tol" "$b_timed_out" "$luna_timed_out" "$b vs LUNA $c ${side}^3")
            done
        fi
        fp32_line=$(luna "$STEPS" "$side" "${la[@]}" x64=0 steps="$STEPS" warm="$WARM")
        echo "fp32 LUNA (not matched) $fp32_line"
        prof_total=$((NSTEPS + WARM))
        base="$RUN_DIR/nsys_luna_${c}_${side}-${job}"
        (module purge; module load gcc/13 cuda/12 nsight_systems/2026
         cd "$RUN_DIR" && PYTHONDONTWRITEBYTECODE=1 nsys profile -t cuda --capture-range=cudaProfilerApi --capture-range-end=stop \
             --cuda-graph-trace=node -o "$base" -f true "$py" -u "$here/luna_grid_time.py" \
             "$side" "${la[@]}" steps="$prof_total" warm="$WARM" cuda_profile=1 >"$base.log" 2>&1
         nsys stats -r cuda_gpu_kern_sum -f csv -o "$base" "$base.nsys-rep" >/dev/null 2>&1) || { cat "$base.log" >&2; exit 1; }
        (module purge; module load gcc/13; "$py" "$here/nsys_kernel_sum.py" "--log=$base.log" "${base}_cuda_gpu_kern_sum.csv" "$NSTEPS" $((side * side * side)) "LUNA ${side}^3 $c")
        for b in FMA EXACT; do
            base="$RUN_DIR/nsys_${b}_${c}_${side}-${job}"
            (module purge; module load gcc/14 cuda/13.0 hdf5-serial nsight_systems/2026
             nsys profile -t cuda --capture-range=cudaProfilerApi --capture-range-end=stop -o "$base" -f true \
                 "${!b}/hydro_sedov" "$side" grid --grid --kernel=cuda "${oa[@]}" --in="$ic" --steps="$prof_total" --warm="$WARM" --cuda-profile \
                 >"$base.log" 2>&1
             nsys stats -r cuda_gpu_kern_sum -f csv -o "$base" "$base.nsys-rep" >/dev/null 2>&1) || { cat "$base.log" >&2; exit 1; }
            (module purge; module load gcc/13; "$py" "$here/nsys_kernel_sum.py" "--log=$base.log" "${base}_cuda_gpu_kern_sum.csv" "$NSTEPS" $((side * side * side)) "$b ${side}^3 $c")
        done
    done
done
