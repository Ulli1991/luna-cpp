#!/bin/bash
# probe-fp32: double against float geometry presets on one gpudev node, four streams on four A100.
#SBATCH -J fp32hydro
#SBATCH -p gpu1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=00:15:00
source /etc/profile.d/modules.sh
module purge; module load gcc/14 cuda/13.0 hdf5-serial
cd /raven/u/uli/luna-cpp-fp32
o=runs-fp32/set; mkdir -p $o; mkdir -p $o bin-$SLURM_JOB_ID; b=bin-$SLURM_JOB_ID
cp build-cuda/hydro_* $b/
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm --format=csv,noheader; nvidia-smi --query-gpu=timestamp,clocks.sm --format=csv,noheader -l 20 > $o/clock-$SLURM_JOB_ID.csv &
P="double geo32 mixed low"
(true
 for n in 256 512; do for m in static moving; do for p in $P; do
   mv=""; [[ $m == moving ]] && mv=--moving
   echo "== kh $n $m $p"; $b/hydro_kh2d $n $mv --precision=$p --out=$o/kh_${n}_${m}_$p | grep -E "^(ours|run|totals|stopped)"
 done; done; done) > $o/kh.out 2>&1
