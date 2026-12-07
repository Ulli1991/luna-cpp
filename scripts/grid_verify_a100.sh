#!/bin/bash
# Like-for-like verification of the fixed grid against LUNA on one A100 node (research_notes/luna-cpp/research_notes/fixed_grid_2026-11-19.md, "Verification"):
# our FMA build and our bit-exact build (LUNA_BIT_EXACT, FMA off as LUNA's kernels) against LUNA's production Pallas step, FP64.
#   sbatch [--nodelist=<node> | --exclude=<node>] --export=ALL,FMA=<dir: hydro_sedov>,EXACT=<dir: hydro_sedov>,OUT=<dir on /ptmp> \
#          -o <logs>/verify-%j.out scripts/grid_verify_a100.sh
# Cases: Sedov minmod and MC (zero-gradient boundaries), LUNA's 3D sound wave (MC, periodic), Sedov with floors (the run-time kernels),
# Sedov with reflective boundaries; at SIDES (256 384). Every run starts from LUNA's own initial state (ic_out= / --in=), 100 steps,
# each with its own CFL dt, the median step after 10; three alternating rounds; whole steps and nsys kernel sums (40 steps).
# Agreement: at 128^3 each case's state after 100 steps, ours against LUNA's. LUNA in FP32: one run per case and size, a reference
# row that is not matched (another precision).
#SBATCH -J grid_verify
#SBATCH -p gpudev
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=00:15:00
set -uo pipefail
source /etc/profile.d/modules.sh
FMA="${FMA:?}" EXACT="${EXACT:?}" OUT="${OUT:?}"
SIDES="${SIDES-256 384}" ROUNDS="${ROUNDS:-3}" CASES="${CASES:-sedov-minmod sedov-mc sound-mc sedov-floors sedov-reflective}"
AGREE="${AGREE-$CASES}"  # cases checked for agreement at 128^3 (empty: none); SIDES empty: agreement only
STEPS="${STEPS:-100}" WARM="${WARM:-10}" NSTEPS="${NSTEPS:-40}"  # timed steps (median after WARM) and nsys steps; short gpudev jobs use fewer
here="${SLURM_SUBMIT_DIR:-.}/scripts"
py="${LUNA_ENV:-$HOME/jax-env}/bin/python"
job="${SLURM_JOB_ID:-0}"
mkdir -p "$OUT"
echo "node $(hostname) job $job"
nvidia-smi --query-gpu=name,uuid,clocks.sm,clocks.max.sm,clocks.applications.graphics --format=csv,noheader
nvidia-smi --query-gpu=timestamp,clocks.sm,utilization.gpu,power.draw,temperature.gpu --format=csv,noheader -l 1 >"$OUT/clock-$job.csv" &
logger=$!
trap 'kill $logger 2>/dev/null' EXIT
for b in FMA EXACT; do echo "build $b: $(cat ${!b}/luna_build_info.txt 2>/dev/null || echo "${!b}")"; done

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
    sedov-minmod) echo "--limiter=minmod" ;;
    sedov-mc) echo "--limiter=mc" ;;
    sound-mc) echo "--limiter=mc --boundary=periodic --length=1 --gamma=1.6666666666666667 --t-end=1e30" ;;
    sedov-floors) echo "--limiter=minmod --floors" ;;
    sedov-reflective) echo "--limiter=minmod --boundary=reflective" ;;
    esac
}
luna() {  # N args... -> luna_run line
    (module purge; module load gcc/13 cuda/12
     cd "$OUT" && PYTHONDONTWRITEBYTECODE=1 "$py" -u "$here/luna_grid_time.py" "$@" 2>&1 | grep -E "^luna_run|Error|error" | tail -2)
}
ours() {  # dir N flags... -> run line
    (module purge; module load gcc/14 cuda/13.0 hdf5-serial
     "$1/hydro_sedov" "$2" grid --grid --kernel=cuda "${@:3}" 2>&1 | grep -E "^run|rror" | tail -2)
}
ic_of() {  # case N -> the initial state file (Sedov cases share one)
    local p=sedov
    [[ $1 == sound-* ]] && p=sound
    echo "$OUT/U0_${p}_$2.npy"
}
for side in $SIDES 128; do
    list=$CASES; [[ $side == 128 ]] && list=$AGREE
    for c in $list; do
        ic=$(ic_of $c $side)
        read -r -a la <<< "$(luna_args $c)"
        read -r -a oa <<< "$(ours_args $c)"
        if [[ $side == 128 ]]; then  # agreement only
            rm -f "$ic" "$OUT/luna_${c}_128.npy" "$OUT/FMA_${c}_128.npy" "$OUT/EXACT_${c}_128.npy"
            luna 128 "${la[@]}" steps=100 warm=10 ic_out="$ic" out="$OUT/luna_${c}_128.npy" >/dev/null || exit 1
            [[ -s "$ic" && -s "$OUT/luna_${c}_128.npy" ]] || { echo "FAIL: missing LUNA 128^3 output for $c"; exit 1; }
            for b in FMA EXACT; do
                ours ${!b} 128 "${oa[@]}" --in="$ic" --steps=100 --warm=10 --out="$OUT/${b}_${c}_128.npy" >/dev/null || exit 1
                [[ -s "$OUT/${b}_${c}_128.npy" ]] || { echo "FAIL: missing $b 128^3 output for $c"; exit 1; }
                tol="--rtol=0"; [[ $b == FMA ]] && tol="--rtol=1e-10"
                (module purge; module load gcc/13; "$py" "$here/grid_compare.py" "$tol" "$OUT/${b}_${c}_128.npy" "$OUT/luna_${c}_128.npy" "$b vs LUNA $c 128^3") || exit 1
            done
            continue
        fi
        echo "== ${side}^3 $c"
        for round in $(seq 1 "$ROUNDS"); do
            echo "round $round LUNA $(luna $side "${la[@]}" steps=$STEPS warm=$WARM ic_out="$ic")"
            for b in FMA EXACT; do echo "round $round $b $(ours ${!b} $side "${oa[@]}" --in="$ic" --steps=$STEPS --warm=$WARM)"; done
        done
        echo "fp32 LUNA (not matched) $(luna $side "${la[@]}" x64=0 steps=$STEPS warm=$WARM)"
        base="$OUT/nsys_luna_${c}_$side-$job"
        (module purge; module load gcc/13 cuda/12 nsight_systems/2026
         cd "$OUT" && PYTHONDONTWRITEBYTECODE=1 nsys profile -t cuda --cuda-graph-trace=node -o "$base" -f true "$py" -u "$here/luna_grid_time.py" \
             $side "${la[@]}" steps=$NSTEPS warm=$WARM >"$base.log" 2>&1
         nsys stats -r cuda_gpu_kern_sum -f csv -o "$base" "$base.nsys-rep" >/dev/null 2>&1)
        (module purge; module load gcc/13; "$py" "$here/nsys_kernel_sum.py" "--warm=$WARM" "${base}_cuda_gpu_kern_sum.csv" $NSTEPS $((side * side * side)) "LUNA ${side}^3 $c")
        for b in FMA EXACT; do
            base="$OUT/nsys_${b}_${c}_$side-$job"
            (module purge; module load gcc/14 cuda/13.0 hdf5-serial nsight_systems/2026
             nsys profile -t cuda -o "$base" -f true ${!b}/hydro_sedov $side grid --grid --kernel=cuda "${oa[@]}" --in="$ic" --steps=$NSTEPS --warm=$WARM \
                 >"$base.log" 2>&1
             nsys stats -r cuda_gpu_kern_sum -f csv -o "$base" "$base.nsys-rep" >/dev/null 2>&1)
            (module purge; module load gcc/13; "$py" "$here/nsys_kernel_sum.py" "--warm=$WARM" "${base}_cuda_gpu_kern_sum.csv" $NSTEPS $((side * side * side)) "$b ${side}^3 $c")
        done
    done
done
