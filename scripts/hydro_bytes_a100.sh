#!/bin/bash
# Hydro bytes levers against main in one A100 job (docs/measurements.md, "Hydro bytes"). Modes: speed (Sedov 40 steps, moving
# and static), bits (as hydro_levers_a100.sh), tend. RUNS: "name=dir[@flag+flag][%ENV=v,ENV=v]" ...
#SBATCH -J hydro_bytes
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
mode="${1:-speed}" side="${2:-128}"
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm --format=csv,noheader
here="${HERE:-/raven/u/uli/luna-cpp-hbytes/scripts}"
parse() {  # name=dir[@flag+flag][%A=1,B=2]: sets name, dir, flags, envs
    local r="$1" e=""
    [[ "$r" == *%* ]] && e="${r#*%}" r="${r%%%*}"
    name="${r%%=*}" rest="${r#*=}" dir="${rest%%@*}" flags="" envs="$(echo "$e" | tr ',' ' ')"
    [[ "$rest" == *@* ]] && flags="$(echo "${rest#*@}" | tr '+' ' ')"
}
case "$mode" in
speed)
    for round in ${ROUNDS:-1 2}; do
        for mesh in ${MESHES:---moving static}; do
            for b in $RUNS; do
                parse "$b"
                echo "== $name ${side}^3 $mesh round $round $flags $envs"
                env $envs "$dir/hydro_sedov" "$side" jittered --steps=40 --memory ${mesh/static/} $flags | grep -E "^(run|phases|throughput|memory: phase=steps)"
            done
        done
    done
    ;;
bits)
    for b in $RUNS; do
        parse "$b"
        for run in "" "--moving" "--order=0" "--update=cell --moving" "--riemann=hll --moving" "--precision=double --moving" "--precision=grad16 --moving" "--precision=low --moving"; do
            tag="$(echo "$run" | tr -d ' -=')"
            env $envs "$dir/hydro_sedov" 128 jittered $run $flags --snapshots=1 --steps=50 --out="$OUT/bits_${tag:-static}_$name" > /dev/null
        done
        for m in "" --moving; do
            t=${m:-static}; t=${t#--}
            env $envs "$dir/hydro_wave3d" vortex 64 $m $flags --out="$OUT/vortex_${t}_$name.npy" | grep -E "^ours3d" | sed "s/^/$name /"
            echo "kh $t $name: $(env $envs "$dir/hydro_kh2d" 128 $m | grep -E '^(run|totals)' | tr '\n' ' ')"
        done
    done
    bash "$here/snapshot_hash.sh" "$OUT"/bits_* | sort
    for f in "$OUT"/vortex_*.npy; do echo "npy $(basename "$f") $(sha256sum < "$f" | cut -c1-16)"; done
    ;;
tend)
    export PYTHONPATH="${LUNA_DIR:-/raven/u/uli/LUNA}/src"
    for b in $RUNS; do
        parse "$b"
        echo "== $name ${side}^3 moving to t_end $flags $envs"
        env $envs "$dir/hydro_sedov" "$side" jittered --moving --snapshots=1 $flags --out="$OUT/tend_$name" | grep -E "^(run|fallbacks)"
        "${PY:-$HOME/jax-env/bin/python}" "$here/sedov_field_l1.py" "$OUT/tend_$name"
    done
    ;;
esac
